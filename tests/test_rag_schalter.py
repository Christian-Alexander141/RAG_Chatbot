import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from fastapi.testclient import TestClient
from langchain.tools import ToolRuntime
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from Agents import chat_agent, tools
from rag_chatpipline import api_server, config, ollama_models

KOMPLEX = "Vergleiche die Reisekostenrichtlinie mit der Homeoffice-Regelung und begründe, welche strenger ist."

LOKAL = {"klein:2b": ["completion", "tools"]}
SIZES = {"klein:2b": 2.0}


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def antwort_agent(*entwuerfe):
    """Agent, der keine Tools ruft: pro Zug ein Entwurf."""
    return chat_agent.build_agent(model=ScriptedModel(responses=[AIMessage(content=t) for t in entwuerfe]))


@pytest.fixture(autouse=True)
def kein_echtes_chat_modell(monkeypatch):
    """Ohne Chat-Modell antwortet der Agent direkt."""
    monkeypatch.setattr(chat_agent, "get_chat_model", lambda *a, **k: None)


def _tool_namen(agent):
    return set(agent.nodes["tools"].bound.tools_by_name)


def test_rag_aus_ruft_retrieve_context_nicht_auf_und_meldet_kein_retrieval(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    suchen = []
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: suchen.append(query) or "")
    agent = antwort_agent("Die Miete liegt bei 12 Euro.")

    events = list(chat_agent.chat_stream("Wie hoch ist die Miete in Berlin?", agent=agent, rag=False))
    kinds = [e["event"] for e in events]

    assert suchen == []  # keine Dokumentsuche
    assert "retrieval_start" not in kinds and "retrieval_end" not in kinds
    assert "agent_start" in kinds and kinds[-1] == "done"
    assert events[-1]["result"]["text"].startswith("Die Miete liegt bei 12 Euro.")


def test_rag_an_sucht_und_meldet_retrieval_wie_bisher(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    suchen = []
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: suchen.append(query) or "")
    agent = antwort_agent("Die Miete liegt bei 12 Euro.")

    events = list(chat_agent.chat_stream("Wie hoch ist die Miete in Berlin?", agent=agent, rag=True))
    kinds = [e["event"] for e in events]

    assert len(suchen) == 1
    assert kinds.index("retrieval_start") < kinds.index("retrieval_end") < kinds.index("agent_start")


def test_dokumentanfrage_mit_rag_aus_geht_an_den_agenten(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    aufrufe = []

    def fake_find(message):
        aufrufe.append(message)
        return ["reisekosten.md"]

    monkeypatch.setattr(chat_agent, "_find_documents", fake_find)
    agent = antwort_agent("Antwort vom Agenten.")

    events = list(chat_agent.chat_stream("Gib mir die Reisekostenrichtlinie", agent=agent, rag=False))
    kinds = [e["event"] for e in events]
    assert aufrufe == []  # die Dokumentsuche wird gar nicht erst gefragt
    assert "lookup_start" not in kinds and "agent_start" in kinds

    # Kontrolle mit rag=True: die Dokumentanfrage landet wie bisher in der Dokumentsuche
    events2 = list(chat_agent.chat_stream("Gib mir die Reisekostenrichtlinie", agent=agent, rag=True))
    kinds2 = [e["event"] for e in events2]
    assert aufrufe == ["Gib mir die Reisekostenrichtlinie"]
    assert "lookup_start" in kinds2 and "agent_start" not in kinds2


def test_gebauter_agent_hat_mit_rag_aus_kein_search_documents():
    agent_an = chat_agent.build_agent(model=ScriptedModel(responses=[AIMessage(content="x")]), rag=True)
    agent_aus = chat_agent.build_agent(model=ScriptedModel(responses=[AIMessage(content="x")]), rag=False)
    namen_an, namen_aus = _tool_namen(agent_an), _tool_namen(agent_aus)
    assert "search_documents" in namen_an
    assert "search_documents" not in namen_aus
    # die anderen Tools bleiben: Dateien, Bild, Video
    assert {"list_files", "read_file", "write_file", "generate_image", "generate_video"} <= namen_aus


def test_get_agent_cache_schluessel_enthaelt_rag(workspace, monkeypatch):
    gebaute = []
    monkeypatch.setattr(chat_agent, "build_agent", lambda **kwargs: gebaute.append(kwargs) or object())
    chat_agent._agents.clear()

    a1 = chat_agent.get_agent("m:1b", None, rag=True)
    a2 = chat_agent.get_agent("m:1b", None, rag=True)
    a3 = chat_agent.get_agent("m:1b", None, rag=False)

    assert a1 is a2 and a1 is not a3
    assert gebaute[0]["rag"] is True and gebaute[1]["rag"] is False
    assert ("m:1b", (), True) in chat_agent._agents and ("m:1b", (), False) in chat_agent._agents


def test_agent_prompt_mit_rag_aus_enthaelt_ausschalt_satz():
    prompt_aus = chat_agent.agent_prompt(rag=False)
    prompt_an = chat_agent.agent_prompt(rag=True)
    assert "Firmenwissen ist für diese Anfrage ausgeschaltet" in prompt_aus
    assert "Durchsuche keine Firmendokumente" in prompt_aus
    assert "Treffer aus den Firmendokumenten" not in prompt_aus
    assert "Firmenwissen: Passende Dokumentauszüge" in prompt_an
    assert "ausgeschaltet" not in prompt_an


def test_agent_prompt_wird_mit_rag_aus_im_echten_lauf_angezeigt(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    seen = []

    class RecordingModel(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            seen.append(messages[0].content)
            return super()._generate(messages, *args, **kwargs)

    agent = chat_agent.build_agent(model=RecordingModel(responses=[AIMessage(content="ok")]), rag=False)
    chat_agent.chat("Wie hoch ist die Miete in Berlin?", agent=agent, rag=False)
    assert "Firmenwissen ist für diese Anfrage ausgeschaltet" in seen[0]
    assert "Treffer aus den Firmendokumenten" not in seen[0]


def test_writer_nachricht_mit_rag_aus_haengt_satz_vor_die_schlussanweisung():
    msgs = chat_agent._writer_messages([], "Frage?", "", [], "Entwurf.", rag=False)
    human = msgs[-1].content
    satz = ("Firmenwissen ist ausgeschaltet: Beantworte die Frage aus deinem allgemeinen Wissen "
            "und erwähne keine Firmendokumente.")
    assert satz in human
    assert human.index(satz) < human.index("Schreibe jetzt die endgültige Antwort an den Nutzer.")

    msgs_an = chat_agent._writer_messages([], "Frage?", "", [], "Entwurf.", rag=True)
    assert satz not in msgs_an[-1].content


def test_rag_aus_herkunftszeile_und_kein_eintrag_im_wissensluecken_protokoll(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    luecken = []
    monkeypatch.setattr(chat_agent.feedback, "log_luecke", lambda frage: luecken.append(frage))
    agent = antwort_agent("Die Miete liegt bei 12 Euro.")

    result = chat_agent.chat("Wie hoch ist die Miete in Berlin?", agent=agent, rag=False)

    assert result["text"].endswith("(Firmenwissen ausgeschaltet: Antwort aus dem internen Wissen des Modells.)")
    assert luecken == []  # bei abgeschaltetem Firmenwissen ist das keine Wissenslücke


def test_rag_an_herkunft_wie_bisher_und_wissensluecke_wird_geloggt(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    luecken = []
    monkeypatch.setattr(chat_agent.feedback, "log_luecke", lambda frage: luecken.append(frage))
    agent = antwort_agent("Die Miete liegt bei 12 Euro.")

    result = chat_agent.chat("Wie hoch ist die Miete in Berlin?", agent=agent, rag=True)

    assert "Antwort aus dem internen Wissen des Modells" in result["text"]
    assert "Firmenwissen ausgeschaltet" not in result["text"]
    assert luecken == ["Wie hoch ist die Miete in Berlin?"]


def test_router_und_rag_aus_kombinierbar(workspace, vector_store, monkeypatch):
    """auto_models und rag sind unabhängig: mit rag=False routet der Router trotzdem, sucht aber nicht."""
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(ollama_models, "local_models", lambda: dict(LOKAL))
    monkeypatch.setattr(ollama_models, "cloud_models", lambda: {})
    monkeypatch.setattr(ollama_models, "parameter_sizes", lambda: dict(SIZES))
    suchen = []
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: suchen.append(query) or "")
    agent = antwort_agent("Antwort vom Agenten.")

    events = list(chat_agent.chat_stream(KOMPLEX, agent=agent, auto_models=True, rag=False))
    kinds = [e["event"] for e in events]

    routing = next(e for e in events if e["event"] == "routing")
    assert routing["stufe"] == "komplex" and routing["ziel"] == "klein"  # nur kleines lokales Modell da
    assert suchen == [] and "retrieval_start" not in kinds
    assert kinds.index("routing") < kinds.index("agent_start")


def _call(name: str, args: dict, context) -> dict:
    """Tool-Aufruf mit Runtime, wie der Agent sie injiziert."""
    runtime = ToolRuntime(state={}, context=context, config={}, stream_writer=None, tool_call_id="1", store=None)
    return {"type": "tool_call", "name": name, "args": {**args, "runtime": runtime}, "id": "1"}


def _text(result) -> str:
    return getattr(result, "content", result)


def test_datei_tools_sperren_dokumentenordner_bei_rag_aus(workspace):
    (config.DOCUMENTS_DIR / "x.md").write_text("intern", encoding="utf-8")
    (config.UPLOADS_DIR / "y.md").write_text("upload", encoding="utf-8")
    ctx = chat_agent.TurnContext(rag=False)

    liste = _text(tools.list_files.invoke(_call("list_files", {"path": "."}, ctx)))
    assert "Dateien" not in liste and "Uploads" in liste
    assert _text(tools.list_files.invoke(_call("list_files", {"path": "Dateien"}, ctx))) == tools.FIRMENWISSEN_GESPERRT

    treffer = _text(tools.search_files.invoke(_call("search_files", {"pattern": "**/*.md"}, ctx)))
    assert "y.md" in treffer and "x.md" not in treffer  # Uploads ja, Firmendokumente nein

    assert _text(tools.read_file.invoke(_call("read_file", {"path": "Dateien/x.md"}, ctx))) == tools.FIRMENWISSEN_GESPERRT
    # ../ löst _resolve auf; verglichen wird nur der aufgelöste Pfad
    assert _text(tools.read_file.invoke(_call("read_file", {"path": "Dateien/../Dateien/x.md"}, ctx))) == tools.FIRMENWISSEN_GESPERRT
    assert _text(tools.write_file.invoke(_call("write_file", {"path": "Dateien/neu.txt", "content": "neu"}, ctx))) == tools.FIRMENWISSEN_GESPERRT
    assert not (config.DOCUMENTS_DIR / "neu.txt").exists()
    assert _text(tools.make_directory.invoke(_call("make_directory", {"path": "Dateien/neu"}, ctx))) == tools.FIRMENWISSEN_GESPERRT
    assert not (config.DOCUMENTS_DIR / "neu").exists()


def test_datei_tools_bei_rag_an_und_ohne_kontext_wie_bisher(workspace):
    (config.DOCUMENTS_DIR / "x.md").write_text("intern", encoding="utf-8")
    for ctx in (chat_agent.TurnContext(rag=True), None):
        assert _text(tools.read_file.invoke(_call("read_file", {"path": "Dateien/x.md"}, ctx))) == "intern"
        assert "Dateien" in _text(tools.list_files.invoke(_call("list_files", {"path": "."}, ctx)))
        assert "x.md" in _text(tools.search_files.invoke(_call("search_files", {"pattern": "**/*.md"}, ctx)))


def test_ende_zu_ende_tool_ausgang_ist_der_sperrtext(workspace, vector_store, monkeypatch):
    """chat_stream(rag=False) mit einem Agenten, der read_file auf die Firmendokumente aufruft."""
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    (config.DOCUMENTS_DIR / "x.md").write_text("intern", encoding="utf-8")
    agent = chat_agent.build_agent(
        model=ScriptedModel(responses=[
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"path": "Dateien/x.md"}, "id": "c1"}]),
            AIMessage(content="Dazu kann ich nichts sagen."),
        ]),
        rag=False,
    )

    events = list(chat_agent.chat_stream("Lies bitte die Datei", agent=agent, rag=False))

    tool_end = next(e for e in events if e["event"] == "tool_end" and e["name"] == "read_file")
    assert tool_end["output"] == tools.FIRMENWISSEN_GESPERRT


def test_tool_schema_enthaelt_kein_runtime():
    """Das Modell sieht den Runtime-Parameter nicht."""
    for t in (tools.list_files, tools.read_file, tools.write_file, tools.make_directory, tools.search_files):
        assert "runtime" not in t.tool_call_schema.model_json_schema().get("properties", {})


def test_write_file_limit_drei_neue_dateien_pro_zug(workspace):
    ctx = chat_agent.TurnContext()
    for i in range(3):
        out = _text(tools.write_file.invoke(_call("write_file", {"path": f"neu{i}.txt", "content": "x"}, ctx)))
        assert "geschrieben" in out
    assert ctx.geschrieben == 3

    out = _text(tools.write_file.invoke(_call("write_file", {"path": "neu3.txt", "content": "x"}, ctx)))
    assert out == "Pro Anfrage lege ich höchstens 3 Dateien an. Frag bitte nach, wenn du mehr brauchst."
    assert not (config.WORKSPACE_DIR / "neu3.txt").exists()

    frischer_zug = chat_agent.TurnContext()  # neuer Kontext (neuer Zug) darf wieder schreiben
    out = _text(tools.write_file.invoke(_call("write_file", {"path": "neu3.txt", "content": "x"}, frischer_zug)))
    assert "geschrieben" in out

    ohne_kontext = _text(tools.write_file.invoke(_call("write_file", {"path": "frei.txt", "content": "x"}, None)))
    assert "geschrieben" in ohne_kontext  # ohne Kontext gibt es keine Grenze


def test_write_file_limit_haelt_bei_parallelen_tool_aufrufen(workspace):
    """LangGraph führt die Tool-Calls einer Antwort in Threads aus: 8 write_file-Aufrufe in einer
    Antwort dürfen trotzdem nur 3 Dateien anlegen — 20 Läufe mit je neuem Kontext und leerem Ordner."""
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "write_file", "args": {"path": f"Uploads/f{j}.txt", "content": "x"}, "id": f"c{j}"}
            for j in range(8)
        ]),
        AIMessage(content="fertig"),
    ])
    agent = chat_agent.build_agent(model=model, tools=[tools.write_file])

    for lauf in range(20):
        for p in config.UPLOADS_DIR.glob("f*.txt"):
            p.unlink()
        model.i = 0  # Fake-Modell zurücksetzen
        ctx = chat_agent.TurnContext(rag=True)
        agent.invoke({"messages": [HumanMessage("schreib die dateien")]},
                     config={"configurable": {"thread_id": f"limit-{lauf}"}}, context=ctx)
        dateien = list(config.UPLOADS_DIR.glob("f*.txt"))
        assert len(dateien) == 3, f"Lauf {lauf}: {len(dateien)} Dateien statt 3"
        assert ctx.geschrieben == 3


def test_prompt_bei_rag_aus_sperrt_den_dateien_ordner():
    prompt = chat_agent.agent_prompt(rag=False)
    assert "Öffne, durchsuche oder liste keine Dateien im Ordner Dateien/ (Firmendokumente)." in prompt


def test_agent_prompt_dateiwerkzeuge_nur_auf_ausdruecklichen_wunsch():
    prompt = " ".join(chat_agent.AGENT_PROMPT.split())  # Zeilenumbrüche im Prompt ignorieren
    assert "Nutze sie nur, wenn der Nutzer ausdrücklich mit Dateien arbeiten will" in prompt
    assert "Bei Wissensfragen, Smalltalk oder einem Test wie „test“ öffnest und schreibst du keine Dateien." in prompt


def test_api_reicht_rag_an_chat_weiter(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(api_server.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    monkeypatch.setattr(chat_agent, "get_agent", lambda *a, **k: antwort_agent("API-Antwort."))

    aufgezeichnet = {}
    echtes_chat = chat_agent.chat

    def chat_spy(message, chat_id=None, **kwargs):
        aufgezeichnet.clear()
        aufgezeichnet.update(kwargs)
        return echtes_chat(message, chat_id, **kwargs)

    monkeypatch.setattr(chat_agent, "chat", chat_spy)
    client = TestClient(api_server.app)

    client.post("/chat", json={"message": "Hallo!", "rag": False})
    assert aufgezeichnet.get("rag") is False

    client.post("/chat", json={"message": "Hallo!"})
    assert aufgezeichnet.get("rag") is True  # Standard: Firmenwissen an
