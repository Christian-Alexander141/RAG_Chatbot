"""Chainlit-Oberfläche für den Firmen-Chatbot.

- Linke Seitenleiste: alte Chats (Chainlit-Historie, gespeichert in SQLite)
- Rechte Seitenleiste "Wissensquellen", geöffnet über das Buch-Symbol neben dem Eingabefeld:
  Dokumente hochladen, ansehen und entfernen (nicht mehr automatisch bei jedem neuen Chat)
- Antworten werden gestreamt, die Arbeitsschritte des Agenten erscheinen als Schritte
- Benutzermenü > Einstellungen: Sprach-, Bild- und Videomodelle für Chat und Agenten wählen (pro Nutzer gespeichert)
- Angehängte Dateien: Dokumente gehen in die Wissensbasis, alles andere (z. B. Bilder) nach workspace/Uploads/.
  Der Agent bekommt die Pfade mitgeteilt, damit eigene neuronale Netze oder der Video-Agent sie nutzen können.
- Spracheingabe: Mikrofon-Knopf neben dem Eingabefeld. Die Aufnahme wird lokal mit Whisper in Text umgewandelt
  und dann wie eine getippte Nachricht beantwortet.
- Beispielfragen (Chips) unter der Begrüßung eines neuen Chats: Ein Klick stellt die Frage. Unter jeder
  neuen Antwort stehen Feedback-Knöpfe, deren Auswertung der Evaluations-Modus zeigt (--mode eval).
- Anmeldung: ohne Login (Nutzer "lokal" oder aus dem Header eines Reverse-Proxys) oder, mit AD_ENABLED=true,
  über eine Anmeldeseite mit dem Konto aus dem Active Directory. Dann wird vor jeder Aktion geprüft, ob das Konto
  noch Zugang hat, und nur Admins wählen das Embedding-Modell, schalten Plugins für alle an und ab und löschen
  oder ersetzen Dokumente. Cloud-Modelle (fremde Server!) wählt jeder Nutzer selbst: in den Einstellungen
  über den Schalter „Cloud-Modelle erlauben“.
- Firmenwissen (Dokumentsuche) lässt sich im Chat über das Auswahlfeld „Firmenwissen“ im Eingabefeld
  an- und abschalten (je Nutzer gespeichert); die automatische Modellwahl über den Schalter in den
  Einstellungen (Standard: ROUTER_DEFAULT). Der Arbeitsschritt „Modellwahl“ zeigt Stufe, Ziel und
  Modelle des Routers.
"""
import asyncio
import logging
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import chainlit as cl
from chainlit.config import config as chainlit_config
from chainlit.data import get_data_layer
from chainlit.input_widget import Select, Switch
from chainlit.types import InputAudioChunk, ThreadDict

import user_settings
import chat_optionen
import example_questions
from Agents import neural_networks, plugins, speech
from Agents.chat_agent import chat_stream, reset_agents, seed_history
from Agents.models import ModelChoice, image_models, language_models, video_models
from history_db import create_data_layer
from rag_chatpipline import ad_auth, config, knowledge_base, ollama_models

logger = logging.getLogger(__name__)

HELP = (
    "Ich beantworte Fragen zu euren Dokumenten, arbeite mit Dateien im Workspace und erzeuge Bilder und Videos.\n\n"
    "- **Dokumente** verwaltest du über das Buch-Symbol neben dem Eingabefeld (Seitenleiste "
    "*Wissensquellen*): hochladen, ansehen und entfernen. Du kannst auch eine Datei "
    "an eine Nachricht anhängen. Ein Dokument direkt bekommst du z. B. mit *„Gib mir die Reisekostenrichtlinie“*.\n"
    "- **Videos** mit Ton: *„Erstelle ein Video von …“* oder nach einem Bild *„Animiere das Bild“*. "
    "Das dauert einige Minuten.\n"
    "- **Spracheingabe:** Mikrofon-Knopf neben dem Eingabefeld drücken, sprechen, zum Beenden erneut drücken.\n"
    "- **Alte Chats** findest du in der linken Seitenleiste.\n"
    "- **Modelle** wählst du im Benutzermenü (oben rechts) unter *Einstellungen*. Dort schaltest du auch die "
    "*automatische Modellwahl* um: Dann wählt der Chatbot je nach Frage ein kleines lokales, ein großes "
    "lokales oder (wenn Cloud-Modelle erlaubt sind) ein Cloud-Modell.\n"
    "- **Firmenwissen an/aus:** Auswahlfeld im Eingabefeld. *Firmenwissen aus* heißt: keine Dokumentsuche, "
    "die Antwort kommt aus dem allgemeinen Wissen des Modells."
)

SETTINGS_LABELS = {
    "chat": ("Chat-Modell", "Formuliert die Antworten an dich."),
    "agent": ("Werkzeug-Agent", "Durchsucht Dokumente und arbeitet mit Dateien. Nur Modelle mit Tool-Calling."),
    "image_prompt": ("Bild- und Video-Agent", "Schreibt aus deinem Bild- oder Videowunsch den Prompt für das Modell."),
    "image": ("Bildmodell", "Erzeugt die Bilder. Weitere Modelle legt man unter models/ ab."),
    "video": ("Videomodell", "Erzeugt die Videos mit Ton. Weitere Modelle legt man unter models/video/ ab."),
}
CLOUD_NOTE = " Cloud-Modelle (Name mit „cloud“) schicken deine Texte an fremde Server."
EMBEDDING_LABEL = (
    "Embedding-Modell (für alle Nutzer)",
    "Sucht in der Wissensbasis nach Bedeutung. Ein Wechsel liest alle Dokumente neu ein.",
)

TOOL_LABELS = {
    "search_documents": "Dokumente durchsuchen",
    "list_files": "Dateien auflisten",
    "read_file": "Datei lesen",
    "write_file": "Datei schreiben",
    "make_directory": "Ordner anlegen",
    "search_files": "Dateien suchen",
    "generate_image": "Bild erzeugen",
    "generate_video": "Video erzeugen",
    "find_document": "Dokument suchen",
}


@cl.data_layer
def data_layer():
    return create_data_layer()


# Chainlit entscheidet beim Start, welche Anmeldung die Oberfläche nutzt: Es wird nur eine der beiden registriert.
if ad_auth.enabled():
    @cl.password_auth_callback
    async def ad_login(username: str, password: str) -> Optional[cl.User]:
        """Anmeldeseite: Benutzername und Passwort werden am Active Directory geprüft."""
        try:
            user = await asyncio.to_thread(ad_auth.authenticate, username, password)
        except ad_auth.ADError as exc:
            logger.error("AD-Anmeldung nicht möglich: %s", exc)
            return None
        if user is None:
            return None
        return cl.User(identifier=user.username, display_name=user.display_name,
                       metadata={"provider": "ad", "email": user.email})
else:
    @cl.header_auth_callback
    async def header_auth(headers) -> Optional[cl.User]:
        """Meldet ohne Login an. Hinter einem Reverse-Proxy mit SSO liefert dieser den Nutzer im Header
        X-Forwarded-User, jeder sieht dann nur seine eigenen Chats. Ohne Proxy teilen sich alle den Nutzer "lokal"."""
        return cl.User(identifier=headers.get("x-forwarded-user") or "lokal", metadata={"provider": "header"})


def _user_id() -> str:
    user = cl.user_session.get("user")
    return user.identifier if user else "lokal"


def _admin_rights() -> bool:
    """Embedding-Modell wählen (gilt für alle), Dokumente löschen oder ersetzen: mit AD nur Admins, ohne AD jeder."""
    return ad_auth.admin_rights(cl.user_session.get("admin"))


def _may_use_cloud() -> bool:
    """Cloud-Modelle schicken die Daten an fremde Server: Sie erscheinen nur, wenn der Nutzer sie in
    seinen Einstellungen ausdrücklich aktiviert hat (Schalter „Cloud-Modelle erlauben“)."""
    return user_settings.cloud(_user_id())


async def _has_access() -> bool:
    """Mit AD: Hat das Konto noch Zugang (nicht gesperrt, deaktiviert, ...)? Sonst ein Hinweis statt einer Antwort.

    Das braucht es für Chats, die schon offen sind: Neue Verbindungen weist der LoginGuard im API-Server ab.
    Ändern sich die Admin-Rechte, passt sich die Modellauswahl an. Die AD-Gruppen landen in der Sitzung:
    Sie bestimmen, welche Plugins der Nutzer bekommt (Plugin.groups).
    """
    if not ad_auth.enabled():
        return True
    access = await asyncio.to_thread(ad_auth.check_access, _user_id())
    if not access.allowed:
        if access.reason == ad_auth.AD_UNREACHABLE:
            text = ("🔒 Dein Zugang lässt sich gerade nicht prüfen, das Active Directory antwortet nicht. "
                    "Bitte später erneut versuchen.")
        else:
            text = "🔒 Dein Zugang zum Chatbot ist beendet. Bei Fragen wende dich bitte an die IT."
        await cl.Message(text).send()
        return False
    previous = cl.user_session.get("admin")
    cl.user_session.set("admin", access.admin)
    cl.user_session.set("groups", access.groups)
    if previous is not None and previous != access.admin:
        await _send_settings()  # z. B. Admin-Rechte weg: Embedding-Auswahl verschwindet, Auswahl neu
    return True


async def _available_models() -> tuple[dict[str, list[str]], list[str]]:
    """Modelle, die dieser Nutzer wählen darf, und die Embedding-Modelle."""
    llms = await cl.make_async(language_models)(_may_use_cloud())
    available = {"chat": llms["chat"], "agent": llms["tools"], "image_prompt": llms["chat"], "image": image_models(),
                 "video": video_models()}
    return available, llms["embedding"]


async def _send_settings() -> None:
    """Zeigt die Modellwahl an (Dialog "Einstellungen") und merkt sich die Wahl für diese Sitzung."""
    available, embeddings = await _available_models()
    choice = user_settings.resolve(user_settings.load(_user_id()), available)
    cl.user_session.set("models", choice)
    widgets = []
    # Automatische Modellwahl ganz oben: Einfache Fragen beantwortet ein kleines lokales Modell,
    # komplexe ein großes; sehr komplexe gehen in die Cloud, wenn Cloud-Modelle erlaubt sind.
    widgets.append(Switch(id="auto_models", label="Automatische Modellwahl",
                          initial=user_settings.auto_models(_user_id()),
                          description="Einfache Fragen beantwortet ein kleines lokales Modell, komplexe ein "
                                      "großes. Sind Cloud-Modelle erlaubt, gehen sehr komplexe Fragen in die "
                                      "Cloud. Die Modelle unten gelten, wenn der Schalter aus ist."))
    # Cloud-Modelle gibt es nur auf ausdrücklichen Wunsch: Der Schalter steht über der Modellauswahl.
    # Gibt es keine (in Ollama eingerichteten) Cloud-Modelle, fehlt der Schalter ganz.
    if await cl.make_async(lambda: bool(ollama_models.cloud_models()))():
        widgets.append(Switch(id="cloud_models", label="Cloud-Modelle erlauben",
                              initial=_may_use_cloud(), description=CLOUD_NOTE.strip()))
    for key, (label, description) in SETTINGS_LABELS.items():
        current = getattr(choice, key)
        values = available[key] or [current]  # ohne Ollama bzw. ohne heruntergeladenes Modell: nur die aktuelle Wahl
        if _may_use_cloud() and key in ("chat", "agent", "image_prompt"):
            description += CLOUD_NOTE
        widgets.append(Select(id=key, label=label, values=values, initial_value=current, description=description))

    # Das Embedding-Modell gehört zur gemeinsamen Wissensbasis, nicht zum Nutzer.
    if _admin_rights():
        current = knowledge_base.embedding_model()
        values = embeddings or [current]
        initial = next((v for v in values if knowledge_base.same_model(v, current)), values[0])
        label, description = EMBEDDING_LABEL
        widgets.append(Select(id="embedding", label=label, values=values, initial_value=initial,
                              description=description))

    # Alle verfügbaren Plugins stehen im Einstellungsdialog: Admins schalten sie an und ab (gilt für
    # alle Nutzer), alle anderen sehen die Liste mit dem aktuellen Zustand.
    disabled = plugins.disabled_names()
    labels = plugins.labels()
    for status in plugins.statuses():
        if not status.ready:
            continue  # schadhafte Plugins bekommen keinen Eintrag, siehe --mode plugins
        plugin = plugins.find(status.name)
        label = labels.get(status.name, status.name)
        notes = []
        if plugin is not None and plugin.groups:
            notes.append("Nur für Gruppen: " + ", ".join(plugin.groups) + ".")
        if not _admin_rights():
            notes.append("Nur Admins können Plugins an- und abschalten.")
        widgets.append(Switch(id=f"plugin_{status.name}", label=f"Plugin: {label}",
                              initial=status.name not in disabled, disabled=not _admin_rights(),
                              description=" ".join(notes) or None))
    await cl.ChatSettings(widgets).send()


@cl.on_settings_update
async def settings_update(settings: dict) -> None:
    if not await _has_access():
        return
    # Schalter „Automatische Modellwahl": je Nutzer gespeichert und in die Sitzung übernommen.
    if "auto_models" in settings:
        an = bool(settings["auto_models"])
        if an != user_settings.auto_models(_user_id()):
            await cl.make_async(user_settings.set_auto_models)(_user_id(), an)
            cl.user_session.set("auto_models", an)
            await cl.Message(f"Automatische Modellwahl ist jetzt **{'an' if an else 'aus'}**.").send()
    # Zuerst der Cloud-Schalter: Er bestimmt, welche Modelle dieser Nutzer überhaupt wählen darf.
    cloud_geaendert = "cloud_models" in settings and bool(settings["cloud_models"]) != _may_use_cloud()
    if cloud_geaendert:
        await cl.make_async(user_settings.set_cloud)(_user_id(), bool(settings["cloud_models"]))
    available, embeddings = await _available_models()
    aktuell = cl.user_session.get("models") or ModelChoice.defaults()
    choice = user_settings.validated(settings, available, aktuell)
    # Klemmt auf die angebotenen Modelle: Wird der Schalter ausgeschaltet, fällt ein gewähltes
    # Cloud-Modell auf das erste verfügbare lokale Modell zurück.
    choice = user_settings.resolve(asdict(choice), available)
    cl.user_session.set("models", choice)
    await cl.make_async(user_settings.save)(_user_id(), choice)
    if cloud_geaendert:
        await _send_settings()  # Dialog neu: Modelllisten mit oder ohne Cloud-Modelle
        if bool(settings["cloud_models"]):
            await cl.Message("Cloud-Modelle sind jetzt **aktiviert**. Bei ihrer Nutzung gehen deine Texte an "
                             "fremde Server — die Auswahllisten zeigen sie jetzt.").send()
        else:
            await cl.Message("Cloud-Modelle sind jetzt **deaktiviert**, es laufen nur noch lokale Modelle.").send()

    embedding = settings.get("embedding")
    # Nur wer darf, und nur ein angebotenes Modell: Auch dieser Wert kommt vom Browser.
    if (embedding and _admin_rights() and embedding in embeddings
            and not knowledge_base.same_model(embedding, knowledge_base.embedding_model())):
        note = cl.Message(f"Die Wissensbasis wird mit **{embedding}** eingelesen. Das gilt für alle Nutzer und kann "
                          "bei vielen Dokumenten etwas dauern …")
        await note.send()
        try:
            added = await cl.make_async(knowledge_base.set_embedding_model)(embedding)
            note.content = f"✅ Die Wissensbasis nutzt jetzt **{embedding}** ({added} Dokumente neu eingelesen)."
        except Exception as exc:
            note.content = f"⚠️ Das Embedding-Modell konnte nicht gewechselt werden: {exc}"
        await note.update()

    # Plugins an- und abschalten (Schalter aus _send_settings). Gilt für alle Nutzer, nur Admins dürfen.
    if _admin_rights():
        known = {s.name for s in plugins.statuses() if s.ready}
        changes: list[tuple[str, bool]] = []
        for name in known:
            key = f"plugin_{name}"
            if key not in settings:
                continue
            wanted = bool(settings.get(key))
            if wanted != (name not in plugins.disabled_names()):
                await cl.make_async(plugins.set_enabled)(name, wanted)
                changes.append((plugins.labels().get(name, name), wanted))
        if changes:
            await cl.make_async(reset_agents)()
            activated = ", ".join(label for label, on in changes if on)
            deactivated = ", ".join(label for label, on in changes if not on)
            parts = [f"**{activated}** aktiviert"] if activated else []
            if deactivated:
                parts.append(f"**{deactivated}** deaktiviert")
            await cl.Message("Plugins geändert (gilt für alle Nutzer): " + " und ".join(parts)
                             + ". Neue Anfragen nutzen die Auswahl sofort.").send()


async def _send_modes() -> None:
    """Auswahlfeld „Firmenwissen“ im Eingabefeld senden; default steht auf der gespeicherten Wahl.
    Setzt auch den Sitzungswert „rag“."""
    rag_an = user_settings.rag(_user_id())
    cl.user_session.set("rag", rag_an)
    await cl.context.emitter.set_modes([cl.Mode(
        id=chat_optionen.FIRMENWISSEN, name="Firmenwissen", options=[
            cl.ModeOption(id=chat_optionen.AN, name="Firmenwissen an", icon="book-open",
                          description="Antworten stützen sich auf die hochgeladenen Firmendokumente.",
                          default=rag_an),
            cl.ModeOption(id=chat_optionen.AUS, name="Firmenwissen aus", icon="book-x",
                          description="Keine Dokumentsuche: Antwort aus dem allgemeinen Wissen des Modells.",
                          default=not rag_an),
        ])])


@cl.on_chat_start
async def start() -> None:
    if not await _has_access():
        return
    cl.user_session.set("auto_models", user_settings.auto_models(_user_id()))
    await _send_settings()
    await _send_modes()
    text = HELP
    networks = await cl.make_async(neural_networks.labels)()
    if networks:
        text += ("\n- **Eigene neuronale Netze:** " + ", ".join(networks.values())
                 + ". Bilder oder Dateien dafür hängst du einfach an die Nachricht an.")
    groups = cl.user_session.get("groups")  # AD-Gruppen: bestimmen, welche Plugins dieser Nutzer bekommt
    mine = await cl.make_async(lambda: [p.label for p in plugins.allowed(groups)])()
    if mine:
        text += ("\n- **Automatisierungen (Plugins):** " + ", ".join(mine)
                 + ". Einfach im Chat darum bitten, z. B. „Leg einen Lead für die Firma Müller an“.")
    # Beispielfragen als Chips: richten sich nach dem, was eingerichtet ist (Dokumente, Plugins, Bildmodell)
    beispiele = await cl.make_async(example_questions.build)(groups)
    welcome = cl.Message(text)
    if beispiele:
        welcome.elements = [cl.CustomElement(name="ExampleChips",
                                            props={"questions": beispiele, "chatId": cl.context.session.thread_id},
                                            display="inline")]
    await welcome.send()  # Wissensquellen öffnet das Buch-Symbol neben dem Eingabefeld


@cl.on_chat_resume
async def resume(thread: ThreadDict) -> None:
    """Alter Chat wird geöffnet: Gesprächsverlauf für Agent und Chat-Modell wiederherstellen."""
    exchanges = [
        (step["type"].removesuffix("_message"), step.get("output") or "")
        for step in thread.get("steps", [])
        if step.get("type") in ("user_message", "assistant_message")
    ]
    if not await _has_access():
        return
    cl.user_session.set("auto_models", user_settings.auto_models(_user_id()))
    await _send_settings()
    await _send_modes()
    models = cl.user_session.get("models")
    await cl.make_async(seed_history)(thread["id"], exchanges, None, models.agent,
                                      cl.user_session.get("groups"))
    cl.user_session.set("thread_named", True)


def _save_upload(source: Path, name: str) -> Path:
    """Legt eine angehängte Datei unter workspace/Uploads/ ab, ohne eine vorhandene zu überschreiben."""
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target = config.UPLOADS_DIR / name
    number = 1
    while target.exists():
        target = config.UPLOADS_DIR / f"{Path(name).stem}_{number}{Path(name).suffix}"
        number += 1
    shutil.copyfile(source, target)
    return target


async def _ingest_attachments(message: cl.Message) -> list[str]:
    """Nimmt angehängte Dateien auf und gibt ihre Pfade im Workspace zurück.

    Dokumente (PDF, Word, Text, CSV, ...) kommen in die Wissensbasis, alles andere (Bilder, Audio, ...) nach Uploads/.
    """
    paths = []
    for element in message.elements or []:
        if not getattr(element, "path", None):
            continue
        name = Path(element.name).name
        try:
            if Path(name).suffix.lower() in knowledge_base.SUPPORTED_SUFFIXES:
                chunks = await cl.make_async(knowledge_base.add_document)(Path(element.path), name,
                                                                          replace=_admin_rights())
                await cl.Message(f"✅ **{name}** zur Wissensbasis hinzugefügt ({chunks} Abschnitte).").send()
                target = config.DOCUMENTS_DIR / name
            else:
                target = await cl.make_async(_save_upload)(Path(element.path), name)
            paths.append(str(target.resolve().relative_to(config.WORKSPACE_DIR.resolve())))
        except knowledge_base.DocumentExistsError:
            await cl.Message(f"⚠️ **{name}** gibt es in der Wissensbasis schon. {ad_auth.REPLACE_DENIED}").send()
        except Exception as exc:
            await cl.Message(f"⚠️ **{name}** konnte nicht aufgenommen werden: {exc}").send()
    return paths


@cl.on_message
async def on_message(message: cl.Message) -> None:
    if not await _has_access():
        return
    attachments = await _ingest_attachments(message)
    text = message.content.strip()
    if not text:
        return
    if attachments:  # So weiß der Agent, unter welchem Pfad er die Dateien an Tools übergeben kann.
        text += "\n\n[Angehängte Dateien im Workspace: " + ", ".join(f"`{p}`" for p in attachments) + "]"
    # Firmenwissen-Schalter: Die getippte Nachricht trägt die aktuelle Wahl in message.modes mit.
    sitzung_rag = bool(cl.user_session.get("rag", True))
    rag_jetzt = chat_optionen.rag_aus_modes(message.modes, sitzung_rag)
    if rag_jetzt != sitzung_rag:  # neue Wahl: in der Sitzung und dauerhaft je Nutzer speichern
        cl.user_session.set("rag", rag_jetzt)
        await cl.make_async(user_settings.set_rag)(_user_id(), rag_jetzt)
    cl.user_session.set("thread_named", True)  # Chainlit benennt den Chat nach der ersten getippten Nachricht
    await _answer(text, question=message.content.strip())


# === Spracheingabe ===
# Der Browser schickt die Aufnahme in kleinen Blöcken (16-Bit-PCM, mono, Abtastrate aus .chainlit/config.toml).
MAX_AUDIO_SECONDS = 300  # Puffer-Obergrenze; erkannt werden höchstens SPEECH_MAX_SECONDS


@cl.on_audio_start
async def audio_start() -> bool:
    """Mikrofon-Knopf gedrückt. True startet die Aufnahme im Browser."""
    if not await _has_access():
        return False
    if not speech.is_installed():
        await cl.Message("⚠️ Die Spracheingabe ist nicht eingerichtet: Das Spracherkennungsmodell fehlt. "
                         "Installation mit `./install.sh` (Windows: `install.bat`).").send()
        return False
    cl.user_session.set("audio", bytearray())
    return True


@cl.on_audio_chunk
async def audio_chunk(chunk: InputAudioChunk) -> None:
    buffer = cl.user_session.get("audio")
    if buffer is None:
        return
    if chunk.isStart:
        buffer.clear()
    if len(buffer) < MAX_AUDIO_SECONDS * chainlit_config.features.audio.sample_rate * 2:
        buffer.extend(chunk.data)


@cl.on_audio_end
async def audio_end() -> None:
    """Mikrofon-Knopf erneut gedrückt: Aufnahme in Text umwandeln und wie eine getippte Nachricht beantworten."""
    try:
        await asyncio.sleep(0.2)  # die letzten Audioblöcke werden parallel verarbeitet
        buffer = cl.user_session.get("audio")
        cl.user_session.set("audio", None)
        if not buffer or not await _has_access():
            return
        try:
            text = await cl.make_async(speech.transcribe_pcm16)(bytes(buffer), chainlit_config.features.audio.sample_rate)
        except Exception as exc:
            await cl.Message(f"⚠️ Die Spracheingabe ist fehlgeschlagen: {exc}").send()
            return
        if not text:
            await cl.Message("🎙️ Ich habe keine Sprache erkannt. Bitte noch einmal versuchen.").send()
            return
        # Erkannten Text als Nachricht des Nutzers anzeigen (wird mit dem Chat gespeichert)
        await cl.Message(content=text, type="user_message", author=_user_id()).send()
        if not cl.user_session.get("thread_named"):
            # Chainlit nennt einen Chat, der per Sprache beginnt, nur "audio". Besser: der erkannte Text.
            cl.user_session.set("thread_named", True)
            if (layer := get_data_layer()) is not None:
                await layer.update_thread(thread_id=cl.context.session.thread_id, name=text[:100])
        await _answer(text)
    finally:
        await cl.context.emitter.task_end()


async def _answer(text: str, question: Optional[str] = None) -> None:
    """Beantwortet eine Nachricht: Ereignisse des Agenten als Arbeitsschritte anzeigen, Antwort streamen.

    question ist die Nachricht des Nutzers ohne die ergänzten Anhänge — sie gehört zum Feedback zur Antwort.
    """
    frage = (question or text).strip()
    answer = cl.Message(content="")
    steps: dict[str, cl.Step] = {}
    current: Optional[cl.Step] = None
    result: Optional[dict] = None

    events = chat_stream(text, cl.context.session.thread_id, models=cl.user_session.get("models"),
                         groups=cl.user_session.get("groups"),
                         auto_models=bool(cl.user_session.get("auto_models", config.ROUTER_DEFAULT)),
                         cloud=_may_use_cloud(),
                         rag=bool(cl.user_session.get("rag", True)))
    done = object()
    try:
        while (event := await cl.make_async(next)(events, done)) is not done:
            kind = event["event"]
            if kind == "routing":
                # Arbeitsschritt „Modellwahl“: sofort abgeschlossen, ersetzt nicht den laufenden Schritt.
                step = cl.Step(name="Modellwahl", type="run")
                step.output = chat_optionen.routing_text(event)
                await step.send()
                await step.update()
            elif kind == "retrieval_start":
                current = cl.Step(name="Wissensbasis durchsuchen", type="retrieval")
                await current.send()
            elif kind == "retrieval_end":
                current.output = "Dokumentauszüge als Kontext bereitgestellt." if event["documents"] else "Wissensbasis ist leer."
                await current.update()
            elif kind == "agent_start":
                current = cl.Step(name="Agent arbeitet", type="run")
                await current.send()
            elif kind == "image_agent_start":
                current = cl.Step(name="Bild-Agent arbeitet", type="run")
                await current.send()
            elif kind == "video_agent_start":
                current = cl.Step(name="Video-Agent arbeitet (dauert einige Minuten)", type="run")
                await current.send()
            elif kind == "lookup_start":
                current = cl.Step(name="Dokumentsuche", type="run")
                await current.send()
            elif kind == "tool_start":
                label = (TOOL_LABELS.get(event["name"]) or neural_networks.labels().get(event["name"])
                         or plugins.labels().get(event["name"], event["name"]))
                step = cl.Step(name=label, type="tool", parent_id=current.id)
                step.input = str(event["args"])
                steps[event["id"]] = step
                await step.send()
            elif kind == "tool_end":
                step = steps[event["id"]]
                step.output = event["output"]
                await step.update()
            elif kind == "write_start":
                current.output = "Fertig."
                await current.update()
                current = cl.Step(name="Antwort formulieren", type="llm")
                await current.send()
            elif kind == "token":
                await answer.stream_token(event["text"])
            elif kind == "done":
                result = event["result"]
    except Exception as exc:
        await cl.Message(f"⚠️ Der Agent ist fehlgeschlagen: {exc}").send()
        return

    if current is not None:
        current.output = "Fertig."
        await current.update()

    # Bilder als Markdown in den Text: so bleiben sie auch in gespeicherten Chats erhalten. Videos lassen sich in
    # Markdown nicht einbetten: Player als Element (nur in diesem Chat) und ein Link, der auch gespeichert bleibt.
    answer.content = (
        result["text"]
        + "".join(f"\n\n![Bild](/images/{name})" for name in result["images"])
        + "".join(f"\n\n[🎬 Video öffnen](/videos/{name})" for name in result.get("videos", []))
    )
    # Feedback-Knöpfe unter der Antwort: Frage und Antwort mitgeben, damit sich die Bewertung ohne den
    # Chat auswerten lässt. In wieder geöffneten alten Chats fehlen die Knöpfe (wie das Vorlesen).
    answer.elements = [
        cl.CustomElement(name="SpeakButton", props={"text": result["text"]}, display="inline"),
        cl.CustomElement(name="FeedbackButtons",
                         props={"question": frage, "answer": result["text"],
                                "chatId": cl.context.session.thread_id},
                         display="inline"),
    ]
    answer.elements += [cl.Video(name=name, url=f"/videos/{name}", display="inline") for name in result.get("videos", [])]
    await answer.send()
