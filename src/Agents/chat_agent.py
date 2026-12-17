"""Chat-Agent mit zwei Modellrollen, beide über Ollama.

- Agent-Modell (AGENT_MODEL, z. B. qwen3:1.7b): ruft die Tools auf (Dateisystem, Bild, Suche).
- Chat-Modell (CHAT_MODEL, z. B. Teuken): formuliert aus Frage, Dokumenttreffern und Tool-Ergebnissen
  die endgültige Antwort. Sind beide Modelle gleich, entfällt dieser zweite Schritt.
- Bildwünsche ("Erstelle ein Bild von ...") gehen statt an den Werkzeug-Agenten direkt an den Bild-Agenten,
  Videowünsche ("Erstelle ein Video von ...", "Animiere das Bild") direkt an den Video-Agenten.
- Eigene neuronale Netze (networks/, siehe docs/eigene-netze.md) bekommt der Werkzeug-Agent als zusätzliche Tools.
- Plugins (plugins/, siehe docs/plugins.md) ebenso: Erweiterungen wie E-Mail- oder Vertriebsautomatisierung.
- Dokumentanfragen ("Gib mir die Reisekostenrichtlinie") beantwortet die deterministische Dokumentsuche ohne Modell.
- Automatische Modellwahl (auto_models=True): model_router stuft die Frage ein und wählt Agent- und
  Chat-Modell (klein/groß/Cloud mit Rückfall und Hinweis); cloud erlaubt dem Router Cloud-Modelle.
- Firmenwissen (rag=False): keine Dokumentsuche und kein search_documents-Tool; die Antwort kommt
  aus dem allgemeinen Wissen des Modells.
- Jede Antwort nennt ihre Herkunft: ein "Quellen:"-Verweis bei Treffern aus den Firmendokumenten, sonst ein
  Hinweis, dass die Antwort aus dem Gesprächsverlauf oder internen Wissen des Modells stammt. Rückfragen
  ("Und was gilt dort?") fließen mit der letzten Frage in die Suche ein.
"""
from __future__ import annotations

import dataclasses
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from rag_chatpipline import config, knowledge_base, ollama_models

from . import document_lookup, feedback, image_agent, model_router, neural_networks, plugins, video_agent
from .models import ModelChoice
from .tools import TOOLS, retrieve_context, search_documents

logger = logging.getLogger(__name__)

FIRMENWISSEN_PUNKT = ("- Firmenwissen: Passende Dokumentauszüge stehen unten im Abschnitt \"Treffer aus den "
                      "Firmendokumenten\".\n  Beantworte Wissensfragen auf Basis dieser Treffer und nenne die "
                      "Quelle (Dateiname). Passt nichts, sage das offen, statt zu raten. Mit search_documents "
                      "kannst du gezielt nachsuchen.")
FIRMENWISSEN_AUS_PUNKT = ("- Firmenwissen ist für diese Anfrage ausgeschaltet: Durchsuche keine Firmendokumente "
                          "und beantworte Wissensfragen aus deinem allgemeinen Wissen. Öffne, durchsuche oder "
                          "liste keine Dateien im Ordner Dateien/ (Firmendokumente).")

AGENT_PROMPT = f"""Du bist der Werkzeug-Agent des internen Firmenassistenten und läufst vollständig lokal.
Antworte auf Deutsch, kurz und sachlich. Deine Antwort geht an einen Redakteur, der daraus die Antwort
für den Nutzer schreibt. Im Nachrichtenverlauf stehen die früheren Fragen und Antworten: Rückfragen
beziehen sich darauf.

Werkzeuge:
{FIRMENWISSEN_PUNKT}
- Dateisystem-Tools (list_files, read_file, write_file, make_directory, search_files): Du arbeitest nur
  im Workspace. Überschreibe Dateien nur, wenn der Nutzer es ausdrücklich verlangt. Nutze sie nur, wenn der
  Nutzer ausdrücklich mit Dateien arbeiten will (z. B. „lies“, „speichere“, „lege an“, „welche Dateien“).
  Bei Wissensfragen, Smalltalk oder einem Test wie „test“ öffnest und schreibst du keine Dateien.
- generate_image: Für Bildwünsche. Beschreibe das gewünschte Bild. Es wird dem Nutzer
  automatisch angezeigt.
- generate_video: Für Videowünsche. Beschreibe das gewünschte Video. Es wird dem Nutzer
  automatisch angezeigt."""

CHAT_PROMPT = """Du bist der interne Assistent des Unternehmens und antwortest auf Deutsch, freundlich, sachlich und präzise.

Schreibe die endgültige Antwort aus dem Material zur aktuellen Frage: Treffer aus den Firmendokumenten,
Ergebnisse von Werkzeugen (Dateien, Bilder, Videos, neuronale Netze) und der Entwurf des Hilfsagenten.
Im Gesprächsverlauf stehen die früheren Fragen und Antworten: Behandle Rückfragen ("und was gilt dort?",
"welche der drei?") als Fortsetzung und beziehe dich auf den Verlauf.
Erfinde nichts dazu. Nenne bei Firmenwissen die Quelle (Dateiname). Sag nur, dass du keine Informationen
hast, wenn weder Gesprächsverlauf noch Material die Frage beantworten.

Beispiel:
Frage: Was kostet Frühstück auf Reisen?
Treffer: [Quelle: reisekosten.md, Seite 3] Die Frühstückspauschale beträgt 6 Euro.
Gute Antwort: Die Frühstückspauschale beträgt 6 Euro (Quelle: reisekosten.md, Seite 3).

Halte die Antwort kurz: erst das Ergebnis, dann höchstens ein Satz Einordnung. Wurde ein Bild oder
Video erzeugt, erwähne nur kurz, dass es unten angezeigt wird."""

MAX_TOOL_OUTPUT = 1500
MAX_HISTORY_MESSAGES = 20

# Je gewähltem Modell und erlaubter Plugin-Auswahl ein Agent bzw. Chat-Modell. Der Verlauf liegt in
# einem gemeinsamen Speicher, damit er erhalten bleibt, wenn jemand das Agent-Modell wechselt.
_agents: dict[tuple[str, tuple[str, ...]], Any] = {}
_chat_models: dict[tuple[str, str], Any] = {}
_checkpointer = InMemorySaver()
_histories: dict[str, list[BaseMessage]] = {}
# Zuletzt erzeugtes Bild je Chat, für "Animiere das Bild"
_last_images: dict[str, str] = {}


@dataclass
class TurnContext:
    """Pro Anfrage einmal gesucht und von Agent und Chat-Modell gemeinsam genutzt."""

    documents: str = ""
    models: Optional[ModelChoice] = None
    # AD-Gruppen des Nutzers, für Plugins mit Gruppen-Einschränkung. None = ohne AD (keine Einschränkung).
    groups: Optional[Sequence[str]] = None
    rag: bool = True  # False: keine Dokumentsuche, der Agent bekommt kein search_documents-Tool
    geschrieben: int = 0  # neue Dateien in diesem Zug (write_file legt höchstens 3 an)


def agent_prompt(groups: Optional[Sequence[str]] = None, rag: bool = True) -> str:
    """AGENT_PROMPT plus die eigenen neuronalen Netze und die für diesen Nutzer erlaubten Plugins.
    rag=False ersetzt den Punkt „Firmenwissen“ durch den Ausschalt-Hinweis."""
    prompt = AGENT_PROMPT if rag else AGENT_PROMPT.replace(FIRMENWISSEN_PUNKT, FIRMENWISSEN_AUS_PUNKT)
    sections = [neural_networks.prompt_section(), plugins.prompt_section(groups)]
    extra = "\n".join(s for s in sections if s)
    return f"{prompt}\n{extra}" if extra else prompt


@dynamic_prompt
def add_retrieved_context(request: ModelRequest) -> str:
    """Hängt die Dokumenttreffer an den Prompt. Kleine Modelle rufen ein Suchtool oft nicht selbst auf."""
    context = getattr(request.runtime, "context", None)
    documents = getattr(context, "documents", "")
    groups = getattr(context, "groups", None)
    rag = getattr(context, "rag", True)
    if not documents:
        return agent_prompt(groups, rag)
    return f"{agent_prompt(groups, rag)}\n\nTreffer aus den Firmendokumenten:\n{documents}"


def _denkt_das_modell(model_name: str) -> bool | None:
    """Denken (Thinking) einschalten? AGENT_REASONING true/false erzwingt es, sonst automatisch,
    wenn Ollama dem Modell die Fähigkeit "thinking" meldet (lokal oder Cloud). Kann Ollama nicht
    gefragt werden: None."""
    if config.AGENT_REASONING is not None:
        return config.AGENT_REASONING
    kanaele = {**ollama_models.local_models(), **ollama_models.cloud_models()}
    return "thinking" in kanaele.get(model_name, [])


def _verfuegbares_modell(model_name: str, faehigkeit: str) -> str:
    """Fällt auf ein installiertes lokales Modell mit der nötigen Fähigkeit zurück, wenn das gewählte
    fehlt — wie bei den Embedding-Modellen. Lokal oder als Cloud-Modell eingetragen bleibt der Name
    unverändert (Cloud-Modelle sind kein Ersatz). Ist Ollama nicht erreichbar oder kein lokales Modell
    passend, bleibt der Name unverändert und die Fehlermeldung kommt wie bisher vom Modellcheck."""
    lokal = ollama_models.local_models()
    if model_name in lokal or model_name in ollama_models.cloud_models():
        return model_name
    if not lokal:
        return model_name
    ersatz = sorted(name for name, kanaele in lokal.items() if faehigkeit in kanaele)
    if not ersatz:
        return model_name
    logger.warning("Modell %s ist nicht installiert, nutze stattdessen %s", model_name, ersatz[0])
    return ersatz[0]


def build_agent(model: Any = None, checkpointer: Any = None, tools: Optional[list] = None,
                model_name: Optional[str] = None, plugin_groups: Optional[Sequence[str]] = None,
                rag: bool = True):
    if model is None:
        from langchain_ollama import ChatOllama

        model_name = _verfuegbares_modell(model_name or config.AGENT_MODEL, "tools")
        knowledge_base.require_ollama_model(model_name)
        # Temperatur niedrig: Der Agent soll Werkzeuge präzise wählen und nichts erfinden.
        model = ChatOllama(
            model=model_name,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0.1,
            reasoning=_denkt_das_modell(model_name),
            num_ctx=config.NUM_CTX,
        )
    if tools is None:
        # Eingebaute Tools, eigene neuronale Netze und die für diesen Nutzer erlaubten Plugins.
        # Nicht erlaubte Plugins bekommt der Agent gar nicht erst: Sie lassen sich nicht aufrufen.
        tools = TOOLS + neural_networks.tools() + plugins.tools(plugin_groups)
        if not rag:
            # Firmenwissen ausgeschaltet: keine Dokumentsuche, die Antwort kommt aus dem Modellwissen.
            tools = [t for t in tools if t is not search_documents]
    return create_agent(
        model=model,
        tools=tools,
        middleware=[add_retrieved_context],
        context_schema=TurnContext,
        checkpointer=checkpointer or InMemorySaver(),
    )


def build_chat_model(name: Optional[str] = None, agent_name: Optional[str] = None):
    """Chat-Modell für die Schlussantwort, oder None, wenn das Agent-Modell selbst antwortet."""
    name = name or config.CHAT_MODEL
    if name == (agent_name or config.AGENT_MODEL):
        return None
    from langchain_ollama import ChatOllama

    name = _verfuegbares_modell(name, "completion")
    knowledge_base.require_ollama_model(name)
    # Das Writer-Modell formuliert für Menschen: etwas wärmer, Denken nach Fähigkeit des Modells.
    return ChatOllama(model=name, base_url=config.OLLAMA_BASE_URL, temperature=0.3,
                      reasoning=_denkt_das_modell(name), num_ctx=config.NUM_CTX)


def get_agent(model_name: Optional[str] = None, groups: Optional[Sequence[str]] = None, rag: bool = True):
    """Agent für dieses Modell, diese Nutzer-Gruppen und diesen Firmenwissen-Schalter (rag).
    Gleiche Kombination teilt sich den Agenten."""
    name = model_name or config.AGENT_MODEL
    key = (name, tuple(p.name for p in plugins.allowed(groups)), rag)
    if key not in _agents:
        config.ensure_dirs()
        _agents[key] = build_agent(checkpointer=_checkpointer, model_name=name, plugin_groups=groups, rag=rag)
    return _agents[key]


def reset_agents() -> None:
    """Wirft die gebauten Agenten weg: Der nächste Chat bindet die Tools neu ein, z. B. wenn in den
    Einstellungen ein Plugin an- oder abgeschaltet wurde. Verläufe bleiben erhalten."""
    _agents.clear()


def get_chat_model(name: Optional[str] = None, agent_name: Optional[str] = None):
    key = (name or config.CHAT_MODEL, agent_name or config.AGENT_MODEL)
    if key not in _chat_models:
        _chat_models[key] = build_chat_model(*key)  # None = bewusst kein zweites Modell
    return _chat_models[key]


def _writer_messages(history: list[BaseMessage], question: str, documents: str,
                     tool_outputs: list[str], draft: str, rag: bool = True) -> list[BaseMessage]:
    sections = [f"Nutzerfrage: {question}"]
    if documents:
        sections.append(f"Treffer aus den Firmendokumenten:\n{documents}")
    if tool_outputs:
        sections.append("Ergebnisse der Werkzeuge:\n" + "\n".join(tool_outputs))
    sections.append(f"Entwurf des Hilfsagenten:\n{draft}")
    if not rag:
        sections.append("Firmenwissen ist ausgeschaltet: Beantworte die Frage aus deinem allgemeinen Wissen "
                        "und erwähne keine Firmendokumente.")
    sections.append("Schreibe jetzt die endgültige Antwort an den Nutzer.")
    return [SystemMessage(CHAT_PROMPT), *history, HumanMessage("\n\n".join(sections))]


def _suchfrage(history: list[BaseMessage], message: str) -> str:
    """Suchanfrage mit der letzten Frage: Rückfragen wie "Und was gilt dort für ...?" greifen sonst ins Leere."""
    letzte = [str(m.content) for m in history if isinstance(m, HumanMessage)]
    return " ".join([*letzte[-1:], message.strip()])[:500]


def _treffer_stuecke(documents: str, tool_messages: list[BaseMessage]) -> list[tuple[str, str]]:
    """([Quelle: …]-Angabe, Text) je Dokumenttreffer oder Suchergebnis eines Werkzeugs."""
    stuecke: list[tuple[str, str]] = []
    for text in [documents, *(str(m.content) for m in tool_messages)]:
        for stueck in text.split("\n\n---\n\n"):
            match = re.search(r"\[Quelle: ([^\]]+)\]", stueck)
            if match:
                stuecke.append((match.group(1).strip(), stueck))
    return stuecke


def _quellen_der_antwort(text: str, documents: str, tool_messages: list[BaseMessage]) -> list[str]:
    """Quellen, auf die sich die Antwort stützt: Dateien, die sie selbst nennt — oder Dokumentstellen,
    mit denen sie deutlich übereinstimmt (auch wenn das Modell die Datei nicht selbst nennt).
    Suchtreffer, die die Antwort nicht verwendet hat, sind keine Quelle."""
    genannt: list[str] = []
    kleintext = text.casefold()
    antwort_woerter = set(re.findall(r"[a-zäöüß]{5,}", kleintext))  # Kennwörter: ab 5 Buchstaben
    for angabe, inhalt in _treffer_stuecke(documents, tool_messages):
        datei = angabe.split(",")[0].strip()
        stamm = datei.rsplit(".", 1)[0]
        treffer_woerter = set(re.findall(r"[a-zäöüß]{5,}", inhalt.casefold()))
        if (datei.casefold() in kleintext or (stamm and stamm.casefold() in kleintext)
                or len(antwort_woerter & treffer_woerter) >= 6):
            if angabe not in genannt:
                genannt.append(angabe)
    return genannt


def _will_wissen(message: str) -> bool:
    """Ob die Nachricht eine Wissensfrage ist: Begrüßungen und Floskeln brauchen keinen Hinweis."""
    text = message.strip()
    return text.endswith("?") or len(text.split()) >= 3


def _herkunfts_anhang(text: str, message: str, documents: str, tool_messages: list[BaseMessage],
                      hat_verlauf: bool, rag: bool = True) -> tuple[str, bool]:
    """Fußzeile zur Herkunft der Antwort: die Quellen der Firmendokumente, oder der Hinweis, dass die
    Antwort ohne Treffer aus Gesprächsverlauf bzw. internem Wissen des Modells stammt. Mit rag=False
    heißt der Hinweis „Firmenwissen ausgeschaltet“.

    Gibt (Fußzeile, aus_modellwissen) zurück. aus_modellwissen ist True, wenn die Antwort sich weder
    auf Firmendokumente noch auf ein Werkzeug stützt — der Chatbot hat aus dem Modell geantwortet.
    """
    quellen = _quellen_der_antwort(text, documents, tool_messages)
    if quellen:
        if re.search(r"(?im)^\s*Quellen?\s*:", text):
            return "", False  # der Writer hat die Quellen schon selbst aufgeführt
        return ("\n\nQuellen: " + "; ".join(quellen), False)
    if tool_messages or not _will_wissen(message):
        return "", False
    if not rag:
        return ("\n\n(Firmenwissen ausgeschaltet: Antwort aus dem internen Wissen des Modells.)", True)
    if hat_verlauf:  # Rückfrage: Die Antwort kann aus dem Verlauf stammen, nicht erst aus dem Modell
        return ("\n\n(Antwort aus dem Gesprächsverlauf oder internen Wissen des Modells; in den "
                "Firmendokumenten wurde nichts zur Frage gefunden.)", True)
    return ("\n\n(Antwort aus dem internen Wissen des Modells; in den Firmendokumenten wurde nichts "
            "zur Frage gefunden.)", True)


def seed_history(chat_id: str, exchanges: list[tuple[str, str]], agent: Any = None,
                 model_name: Optional[str] = None, groups: Optional[Sequence[str]] = None) -> None:
    """Stellt den Verlauf eines gespeicherten Chats wieder her (nach Neustart oder beim Öffnen eines alten Chats).

    exchanges sind (Rolle, Text) mit Rolle "user" oder "assistant". Ein laufender Verlauf wird nicht überschrieben.
    """
    agent = agent or get_agent(model_name, groups)
    thread = {"configurable": {"thread_id": chat_id}}
    if agent.get_state(thread).values.get("messages"):
        return
    messages = [HumanMessage(text) if role == "user" else AIMessage(text) for role, text in exchanges if text.strip()]
    if not messages:
        return
    agent.update_state(thread, {"messages": messages}, as_node="model")
    _histories.setdefault(chat_id, messages[-MAX_HISTORY_MESSAGES:])


def _run_tool_agent(message: str, chat_id: str, agent: Any, context: TurnContext):
    """Lässt den Werkzeug-Agenten arbeiten, meldet seine Tool-Aufrufe und gibt die neuen Nachrichten zurück."""
    yield {"event": "agent_start"}
    turn: list[BaseMessage] = []
    for update in agent.stream(
        {"messages": [HumanMessage(message)]},
        config={"configurable": {"thread_id": chat_id}},
        context=context,
        stream_mode="updates",
    ):
        for node_output in update.values():
            new_messages = node_output.get("messages") if isinstance(node_output, dict) else None
            for m in new_messages if isinstance(new_messages, list) else []:
                turn.append(m)
                if isinstance(m, AIMessage):
                    for call in m.tool_calls:
                        yield {"event": "tool_start", "id": call["id"], "name": call["name"], "args": call["args"]}
                elif isinstance(m, ToolMessage):
                    yield {"event": "tool_end", "id": m.tool_call_id, "name": m.name, "output": str(m.content)}
    return turn


def _run_image_agent(message: str, chat_id: str, agent: Any, models: ModelChoice):
    """Gibt einen Bildwunsch an den Bild-Agenten. Liefert dieselben Ereignisse wie ein generate_image-Aufruf."""
    yield {"event": "image_agent_start"}
    thread = {"configurable": {"thread_id": chat_id}}
    history = agent.get_state(thread).values.get("messages", [])
    prompt = image_agent.write_prompt(message, history, model_name=models.image_prompt)
    call_id = f"image-{uuid.uuid4().hex[:8]}"
    yield {"event": "tool_start", "id": call_id, "name": "generate_image", "args": {"prompt": prompt}}
    content, artifact = image_agent.generate(prompt, models.image)
    yield {"event": "tool_end", "id": call_id, "name": "generate_image", "output": content}

    draft = "Hier ist das Bild." if artifact else content
    # Der Werkzeug-Agent soll im weiteren Gespräch wissen, dass ein Bild erzeugt wurde.
    agent.update_state(thread, {"messages": [HumanMessage(message), AIMessage(draft)]}, as_node="model")
    return [ToolMessage(content, artifact=artifact, name="generate_image", tool_call_id=call_id), AIMessage(draft)]


def _run_video_agent(message: str, chat_id: str, agent: Any, models: ModelChoice):
    """Gibt einen Videowunsch an den Video-Agenten. Liefert dieselben Ereignisse wie ein generate_video-Aufruf."""
    yield {"event": "video_agent_start"}
    thread = {"configurable": {"thread_id": chat_id}}
    history = agent.get_state(thread).values.get("messages", [])
    prompt = video_agent.write_prompt(message, history, model_name=models.image_prompt)
    start = video_agent.start_image(message, _last_images.get(chat_id))
    call_id = f"video-{uuid.uuid4().hex[:8]}"
    yield {"event": "tool_start", "id": call_id, "name": "generate_video", "args": {"prompt": prompt, "start_image": start}}
    content, artifact = video_agent.generate(prompt, models.video, start)
    yield {"event": "tool_end", "id": call_id, "name": "generate_video", "output": content}

    draft = "Hier ist das Video." if artifact else content
    agent.update_state(thread, {"messages": [HumanMessage(message), AIMessage(draft)]}, as_node="model")
    return [ToolMessage(content, artifact=artifact, name="generate_video", tool_call_id=call_id), AIMessage(draft)]


def _find_documents(message: str) -> list[str]:
    if not document_lookup.is_fetch_request(message):
        return []
    try:
        sources = list(knowledge_base.list_sources())
    except Exception:
        logger.warning("Wissensbasis nicht verfügbar", exc_info=True)
        return []
    return document_lookup.find_documents(message, sources)


def _run_document_lookup(message: str, chat_id: str, agent: Any, names: list[str]):
    """Liefert die gefundenen Dokumente als Links, ohne Sprachmodell. Gibt den Antworttext zurück."""
    yield {"event": "lookup_start"}
    call_id = f"lookup-{uuid.uuid4().hex[:8]}"
    yield {"event": "tool_start", "id": call_id, "name": "find_document", "args": {"anfrage": message}}
    text = document_lookup.answer(names)
    yield {"event": "tool_end", "id": call_id, "name": "find_document", "output": ", ".join(names)}
    thread = {"configurable": {"thread_id": chat_id}}
    agent.update_state(thread, {"messages": [HumanMessage(message), AIMessage(text)]}, as_node="model")
    return text


def chat_stream(message: str, chat_id: Optional[str] = None, agent: Any = None,
                chat_model: Any = None, models: Optional[ModelChoice] = None,
                groups: Optional[Sequence[str]] = None, auto_models: bool = False,
                cloud: bool = False, rag: bool = True) -> Iterator[dict[str, Any]]:
    """Wie chat(), liefert aber Ereignisse, sobald sie eintreten (Fortschritt und Antwort-Tokens).

    Ereignisse (Schlüssel "event"): start, routing (nur mit auto_models, vor agent_start), retrieval_start,
    retrieval_end (nur mit rag=True), agent_start, image_agent_start, video_agent_start oder lookup_start,
    tool_start, tool_end, write_start, token, done. "done" enthält unter "result" das Ergebnis wie chat().
    models gibt die Modelle für diesen Zug vor (Einstellungen des Nutzers), sonst gilt die Konfiguration.
    groups sind die AD-Gruppen des Nutzers: Plugins mit Gruppen-Einschränkung (Plugin.groups) bekommt
    der Agent nur, wenn der Nutzer Mitglied ist. None = ohne AD, dann alle Plugins.
    auto_models schaltet die automatische Modellwahl ein (nur auf dem Werkzeug-Agenten-Weg, nicht bei Bild-,
    Video- und Dokumentanfragen): model_router.waehlen() stuft die Nachricht ein und wählt Agent- und
    Chat-Modell; das Ereignis "routing" meldet Stufe, Ziel, Modelle, Gründe und ggf. Rückfall-Hinweis.
    cloud erlaubt dem Router Cloud-Modelle (nur wenn der Nutzer es erlaubt hat). Ein explizit übergebener
    agent oder chat_model hat Vorrang vor den gerouteten Modellen.
    rag=False schaltet das Firmenwissen aus: keine Dokumentsuche (keine retrieval-Ereignisse, keine
    Dokumentanfragen), der Agent bekommt kein search_documents-Tool, und die Antwort kommt aus dem
    allgemeinen Wissen des Modells. Unabhängig kombinierbar mit auto_models.
    """
    chat_id = chat_id or f"chat-{uuid.uuid4().hex[:12]}"
    models = models or ModelChoice.defaults()
    # Router nur auf dem Werkzeug-Agenten-Weg: nicht bei Bild-, Video- und Dokumentanfragen.
    video = video_agent.is_video_request(message)  # vor den Bildern: "Erstelle ein Video aus dem Bild"
    bild = not video and image_agent.is_image_request(message)
    gefundene = None if (video or bild or not rag) else _find_documents(message)
    routing = None
    if auto_models and not video and not bild and not gefundene:
        routing = model_router.waehlen(message, models, cloud)
        models = dataclasses.replace(models, agent=routing.agent, chat=routing.chat)
    agent = agent or get_agent(models.agent, groups, rag)
    chat_model = chat_model or get_chat_model(models.chat, models.agent)
    history = _histories.setdefault(chat_id, [])
    hat_verlauf = bool(history)  # gab es vor diesem Zug schon ein Gespräch?
    abruf_fehler = False  # Wissensbasis nicht erreichbar? Dann ist "kein Treffer" keine Aussage.
    yield {"event": "start", "chat_id": chat_id}

    if video:
        documents = ""
        turn = yield from _run_video_agent(message, chat_id, agent, models)
    elif bild:
        documents = ""
        turn = yield from _run_image_agent(message, chat_id, agent, models)
    elif gefundene:
        text = yield from _run_document_lookup(message, chat_id, agent, gefundene)
        history += [HumanMessage(message), AIMessage(text)]
        del history[:-MAX_HISTORY_MESSAGES]
        yield {"event": "token", "text": text}
        yield {"event": "done", "result": {"chat_id": chat_id, "text": text, "images": [], "videos": [],
                                           "model": "", "stufe": ""}}
        return
    else:
        if routing is not None:
            yield {"event": "routing", "stufe": routing.stufe, "ziel": routing.ziel, "agent": routing.agent,
                   "chat": routing.chat, "gruende": list(routing.gruende), "hinweis": routing.hinweis}
        documents = ""
        if rag:  # rag=False: keine Dokumentsuche, keine retrieval-Ereignisse
            yield {"event": "retrieval_start"}
            try:
                documents = retrieve_context(_suchfrage(history, message), k=3)
            except Exception:
                logger.warning("Wissensbasis nicht verfügbar", exc_info=True)
                abruf_fehler = True
            yield {"event": "retrieval_end", "documents": documents}
        turn = yield from _run_tool_agent(message, chat_id, agent, TurnContext(documents, models, groups, rag))

    tool_messages = [m for m in turn if isinstance(m, ToolMessage)]
    artifacts = [m.artifact for m in tool_messages if isinstance(m.artifact, dict)]
    images = [a["name"] for a in artifacts if "name" in a]
    videos = [a["video"] for a in artifacts if "video" in a]
    if images:
        _last_images[chat_id] = images[-1]
    draft = next((str(m.content) for m in reversed(turn) if isinstance(m, AIMessage)), "").strip()
    if not draft:  # Kleine Modelle antworten nach einem Tool-Aufruf manchmal leer: dann das Tool-Ergebnis zeigen
        draft = "\n\n".join(str(m.content) for m in tool_messages)

    if chat_model is None:
        text = draft
        yield {"event": "token", "text": text}
        # Auch ohne Writer-Modell gehört der Zug in den Verlauf, sonst greifen Rückfragen daneben.
        history += [HumanMessage(message), AIMessage(text)]
        del history[:-MAX_HISTORY_MESSAGES]
    else:
        yield {"event": "write_start"}
        tool_outputs = [f"- {m.name}: {str(m.content)[:MAX_TOOL_OUTPUT]}" for m in tool_messages]
        parts: list[str] = []
        for chunk in chat_model.stream(_writer_messages(history, message, documents, tool_outputs, draft, rag)):
            token = str(chunk.content)
            if token:
                parts.append(token)
                yield {"event": "token", "text": token}
        text = "".join(parts).strip()
        if not text:  # Schreibmodell hat nichts geliefert: Entwurf des Agenten anzeigen
            text = draft
            yield {"event": "token", "text": text}
        history += [HumanMessage(message), AIMessage(text)]
        del history[:-MAX_HISTORY_MESSAGES]

    anhang, aus_modellwissen = _herkunfts_anhang(text, message, documents, tool_messages, hat_verlauf, rag)
    if anhang:  # Herkunft der Antwort: Quellen der Dokumente oder Hinweis auf internes Wissen
        text += anhang
        yield {"event": "token", "text": anhang}
    if aus_modellwissen and rag and not hat_verlauf and not abruf_fehler:
        # Erste Frage, die weder die Firmendokumente noch ein Werkzeug beantwortet hat: aus dem
        # Modell geantwortet. Die Frage landet ohne Nutzername in der Liste der Wissenslücken
        # (memory/wissensluecken.jsonl), die Auswertung zeigt --mode eval. Mit rag=False ist das
        # keine Lücke, denn das Firmenwissen war ausgeschaltet.
        feedback.log_luecke(message)

    # Das Modell der Schlussantwort: das Chat-Modell, oder das Agent-Modell, wenn kein Writer lief.
    antwort_modell = models.chat if chat_model is not None else models.agent
    yield {"event": "done", "result": {"chat_id": chat_id, "text": text, "images": images, "videos": videos,
                                       "model": antwort_modell,
                                       "stufe": routing.stufe if routing is not None else ""}}


def chat(message: str, chat_id: Optional[str] = None, agent: Any = None, chat_model: Any = None,
         models: Optional[ModelChoice] = None, groups: Optional[Sequence[str]] = None,
         auto_models: bool = False, cloud: bool = False, rag: bool = True) -> dict[str, Any]:
    """Schickt eine Nachricht durch Agent und Chat-Modell. Der Verlauf wird pro chat_id gehalten.

    Gibt {"chat_id", "text", "images", "videos", "model", "stufe"} zurück: die in diesem Zug erzeugten
    Bilder und Videos, das Modell der Schlussantwort und die Router-Stufe ("" ohne auto_models).
    groups: AD-Gruppen des Nutzers für Plugins mit Gruppen-Einschränkung (None = ohne AD, alle Plugins).
    auto_models und cloud: automatische Modellwahl durch den Router, siehe chat_stream().
    rag=False schaltet das Firmenwissen (Dokumentsuche) für diesen Zug aus, siehe chat_stream().
    """
    for event in chat_stream(message, chat_id, agent, chat_model, models, groups, auto_models, cloud, rag):
        if event["event"] == "done":
            return event["result"]
    raise RuntimeError("chat_stream ist ohne Ergebnis beendet worden")
