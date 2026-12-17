from pathlib import Path

import importlib

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from Agents import chat_agent
from rag_chatpipline import api_server, config


@pytest.fixture(autouse=True)
def no_real_chat_model(monkeypatch):
    """Tests laden nie echte Ollama-Modelle; ohne Chat-Modell antwortet der Agent direkt."""
    monkeypatch.setattr(chat_agent, "get_chat_model", lambda *args: None)


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted_agent():
    model = ScriptedModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "generate_image", "args": {"prompt": "a cat"}, "id": "c1"}]),
            AIMessage(content="Hier ist dein Bild."),
            AIMessage(content="Gern geschehen."),
        ]
    )
    return chat_agent.build_agent(model=model)


def test_agent_runs_tool_and_collects_images_per_turn(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_BACKEND", "mock")
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    agent = scripted_agent()

    first = chat_agent.chat("Mal eine Katze", agent=agent)
    assert first["text"] == "Hier ist dein Bild."
    assert len(first["images"]) == 1 and (config.IMAGES_DIR / first["images"][0]).exists()

    # zweiter Zug im selben Chat: kein altes Bild wird erneut gemeldet
    second = chat_agent.chat("Danke", chat_id=first["chat_id"], agent=agent)
    assert second["chat_id"] == first["chat_id"] and second["images"] == []


def test_api_chat_and_documents(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_BACKEND", "mock")
    agent = scripted_agent()
    monkeypatch.setattr(chat_agent, "get_agent", lambda *args: agent)
    monkeypatch.setattr(api_server.knowledge_base, "_vector_store", vector_store)
    client = TestClient(api_server.app)

    reply = client.post("/chat", json={"message": "Mal eine Katze"}).json()
    assert reply["text"] == "Hier ist dein Bild." and reply["chatId"]
    # /images ist beim Import fest auf den echten Workspace gemountet, daher nur URL und Datei prüfen
    assert reply["images"][0].startswith("/images/")
    assert (config.IMAGES_DIR / Path(reply["images"][0]).name).exists()

    upload = client.post("/documents", files=[("files", ("../../evil/faq.txt", b"Kaffee ist kostenlos.", "text/plain"))])
    assert upload.json() == [{"name": "faq.txt", "chunks": 1}]
    assert (config.DOCUMENTS_DIR / "faq.txt").exists()
    assert client.get("/documents").json() == [{"name": "faq.txt", "chunks": 1}]
    assert client.post("/documents", files=[("files", ("x.exe", b"MZ"))]).status_code == 400

    assert client.delete("/documents/faq.txt").status_code == 204
    assert client.get("/documents").json() == []
    assert not (config.DOCUMENTS_DIR / "faq.txt").exists()
    root = client.get("/", follow_redirects=False)
    assert root.status_code == 307 and root.headers["location"] == "/ui"
    assert client.get("/ui/").status_code == 200  # Chainlit ist eingebunden


def test_retrieved_documents_are_injected_into_system_prompt(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    doc = config.DOCUMENTS_DIR / "fuhrpark.txt"
    doc.write_text("Firmenwagen buchen nur Abteilungsleiter.", encoding="utf-8")
    chat_agent.knowledge_base.ingest_file(doc)

    seen = []

    class RecordingModel(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            seen.append(messages[0].content)
            return super()._generate(messages, *args, **kwargs)

    agent = chat_agent.build_agent(model=RecordingModel(responses=[AIMessage(content="ok")]))
    chat_agent.chat("Wer bucht den Firmenwagen?", agent=agent)

    assert "Firmenwagen buchen nur Abteilungsleiter." in seen[0]
    assert "fuhrpark.txt" in seen[0]


def test_chat_model_writes_final_answer_from_documents_and_tool_results(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_BACKEND", "mock")
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    doc = config.DOCUMENTS_DIR / "fuhrpark.txt"
    doc.write_text("Firmenwagen buchen nur Abteilungsleiter.", encoding="utf-8")
    chat_agent.knowledge_base.ingest_file(doc)

    prompts = []

    class Writer(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            prompts.append(messages)
            return super()._generate(messages, *args, **kwargs)

    writer = Writer(responses=[AIMessage(content="Nur Abteilungsleiter, steht in fuhrpark.txt."),
                                 AIMessage(content="Teuken-Antwort 2")])
    agent = scripted_agent()

    first = chat_agent.chat("Mal eine Katze und wer bucht den Firmenwagen?", agent=agent, chat_model=writer)
    # Nennt die Antwort eine Datei aus den Treffern, hängt der Agent die Quelle als Fußzeile an
    assert first["text"].startswith("Nur Abteilungsleiter") and len(first["images"]) == 1
    assert "Quellen: fuhrpark.txt" in first["text"]
    material = prompts[0][-1].content
    assert "Abteilungsleiter" in material and "generate_image" in material and "Hier ist dein Bild." in material

    chat_agent.chat("Danke", chat_id=first["chat_id"], agent=agent, chat_model=writer)
    # der zweite Aufruf sieht den bisherigen Verlauf (Frage + Teuken-Antwort)
    assert any("Abteilungsleiter" in getattr(m, "content", "") for m in prompts[1])


def test_chat_stream_reports_progress_and_streams_tokens(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_BACKEND", "mock")
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    writer = ScriptedModel(responses=[AIMessage(content="Fertig.")])

    events = list(chat_agent.chat_stream("Mal eine Katze", agent=scripted_agent(), chat_model=writer))
    kinds = [e["event"] for e in events]

    assert kinds[:4] == ["start", "retrieval_start", "retrieval_end", "agent_start"]
    assert kinds.index("tool_start") < kinds.index("tool_end") < kinds.index("write_start") < kinds.index("token")
    assert next(e for e in events if e["event"] == "tool_start")["name"] == "generate_image"
    assert kinds[-1] == "done" and events[-1]["result"]["text"] == "Fertig."
    assert len(events[-1]["result"]["images"]) == 1


def test_seed_history_restores_context_once(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    seen = []

    class Recorder(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            seen.append([m.content for m in messages])
            return super()._generate(messages, *args, **kwargs)

    agent = chat_agent.build_agent(model=Recorder(responses=[AIMessage(content="Alex.")]))
    chat_agent.seed_history("alt", [("user", "Ich heiße Alex."), ("assistant", "Freut mich.")], agent=agent)
    chat_agent.seed_history("alt", [("user", "NICHT ÜBERSCHREIBEN"), ("assistant", "x")], agent=agent)
    chat_agent.chat("Wie heiße ich?", chat_id="alt", agent=agent)

    assert "Ich heiße Alex." in seen[0] and "Freut mich." in seen[0]
    assert "NICHT ÜBERSCHREIBEN" not in seen[0]


def test_aborted_browser_requests_are_not_logged_as_errors():
    """Chainlits Middleware meldet "No response returned", wenn der Browser eine Anfrage abbricht."""
    import asyncio

    async def chainlit_like(scope, receive, send):
        await receive()  # sieht die Trennung, antwortet nicht mehr
        raise RuntimeError("No response returned.")

    async def broken(scope, receive, send):
        raise RuntimeError("No response returned.")

    async def call(app, first_message):
        async def receive():
            return first_message

        async def send(message):
            pass

        await api_server.IgnoreAbortedRequests(app)({"type": "http", "path": "/ui/login"}, receive, send)

    asyncio.run(call(chainlit_like, {"type": "http.disconnect"}))  # Browser weg: kein Fehler
    with pytest.raises(RuntimeError):  # Browser noch da: echter Fehler, bleibt sichtbar
        asyncio.run(call(chainlit_like, {"type": "http.request", "body": b""}))
    with pytest.raises(RuntimeError):
        asyncio.run(call(broken, {"type": "http.disconnect"}))  # Trennung nie gelesen: ebenfalls sichtbar


def test_documents_panel_needs_open_chat_session():
    """/documents/panel (Buch-Symbol) ohne laufende Chainlit-Sitzung: verständlicher Fehler statt 500."""
    client = TestClient(api_server.app)
    response = client.post("/documents/panel")
    assert response.status_code == 409 and "Chat-Sitzung" in response.json()["detail"]


def test_documents_panel_opens_sidebar_of_own_session(monkeypatch):
    """/documents/panel öffnet die Seitenleiste genau der Sitzung aus dem Chainlit-Cookie."""
    # chainlit.context ist als Paket-Attribut ein LazyProxy (Chainlit-Kontext), patchen braucht das echte Modul.
    chainlit_context = importlib.import_module("chainlit.context")
    chainlit_session = importlib.import_module("chainlit.session")

    import documents_panel

    class FakeSession:  # user=None: ohne AD gehört die Sitzung dem Aufrufer
        user = None

    opened = []

    async def record_open():
        opened.append(True)

    monkeypatch.setattr(chainlit_session.WebsocketSession, "get_by_id", staticmethod(lambda sid: FakeSession() if sid else None))
    monkeypatch.setattr(chainlit_context, "init_ws_context", lambda session: None)
    monkeypatch.setattr(documents_panel, "open_panel", record_open)
    client = TestClient(api_server.app)
    response = client.post("/documents/panel", cookies={api_server.CL_SESSION_COOKIE: "s123"})
    assert response.status_code == 200 and response.json() == {"status": "ok"} and opened == [True]
    # Sitzung eines anderen Nutzers darf niemand übernehmen (Cookie erraten reicht nicht)
    class FakeOtherSession:
        user = type("U", (), {"identifier": "jemand anderes"})

    monkeypatch.setattr(chainlit_session.WebsocketSession, "get_by_id", staticmethod(lambda sid: FakeOtherSession()))
    monkeypatch.setattr(api_server, "_token_user", lambda request: type("U", (), {"identifier": "ich"})())
    response = client.post("/documents/panel", cookies={api_server.CL_SESSION_COOKIE: "s123"})
    assert response.status_code == 401 and "anderen Nutzer" in response.json()["detail"]


def _antwort_agent(entwuerfe: list[str]):
    """Agent, der keine Tools ruft: pro Zug ein Entwurf — gut für Tests von Verlauf und Herkunft."""
    return chat_agent.build_agent(model=ScriptedModel(responses=[AIMessage(content=t) for t in entwuerfe]))


def test_rueckfragen_suchen_mit_der_vorherigen_frage(workspace, vector_store, monkeypatch):
    """"Und was gilt dort?" findet nur Treffer, wenn die letzte Frage mit in die Suche eingeht."""
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    suchen = []
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: suchen.append(query) or "")
    prompts = []

    class Writer(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            prompts.append([str(m.content) for m in messages])
            return super()._generate(messages, *args, **kwargs)

    writer = Writer(responses=[AIMessage(content="Frühstück: 6 Euro."), AIMessage(content="Mittag: 12 Euro.")])
    agent = _antwort_agent(["Entwurf 1.", "Entwurf 2."])

    first = chat_agent.chat("Was steht in der Reisekostenrichtlinie zum Frühstück?", agent=agent, chat_model=writer)
    follow = chat_agent.chat("Und was gilt für Mittagessen?", chat_id=first["chat_id"], agent=agent, chat_model=writer)

    assert suchen[0] == "Was steht in der Reisekostenrichtlinie zum Frühstück?"
    assert "Frühstück" in suchen[1] and "Mittagessen" in suchen[1]  # letzte Frage + Rückfrage
    # der Writer bekommt den Verlauf und die Anweisung, Rückfragen als Fortsetzung zu behandeln
    assert any("Frühstück: 6 Euro." in m for m in prompts[1])
    assert "Rückfragen" in prompts[1][0]  # System-Prompt des Writers
    assert follow["text"].startswith("Mittag: 12 Euro.")


def test_gleiches_modell_haelt_den_verlauf(workspace, vector_store, monkeypatch):
    """Ohne zweites Modell (chat_model=None) gehört jeder Zug trotzdem in den Verlauf."""
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    suchen = []
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: suchen.append(query) or "")

    agent = _antwort_agent(["Ich heiße Alex.", "Du heißt Alex."])
    first = chat_agent.chat("Ich heiße Alex.", agent=agent, chat_model=None)
    follow = chat_agent.chat("Wie heiße ich?", chat_id=first["chat_id"], agent=agent, chat_model=None)

    assert "Ich heiße Alex." in suchen[1]  # die Rückfrage sucht mit der vorherigen Frage
    # Antwort aus dem Gesprächsverlauf, nicht aus den Firmendokumenten: Hinweis nennt den Verlauf
    assert follow["text"].startswith("Du heißt Alex.") and "Gesprächsverlauf" in follow["text"]


def test_antwort_ohne_treffer_weist_auf_internes_wissen_hin(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    writer = ScriptedModel(responses=[AIMessage(content="Die Miete liegt bei 12 Euro.")])
    agent = _antwort_agent(["Entwurf: 12 Euro."])

    result = chat_agent.chat("Wie hoch ist die Miete in Berlin?", agent=agent, chat_model=writer)
    assert "Wissen des Modells" in result["text"] and "Miete" in result["text"]

    # Begrüßungen brauchen den Hinweis nicht, und Werkzeug-Ergebnisse sind keine Antwort aus dem Modellwissen
    agent2 = _antwort_agent(["Hallo!", "Hier ist dein Bild."])
    writer2 = ScriptedModel(responses=[AIMessage(content="Hallo!"), AIMessage(content="Hier ist dein Bild.")])
    first = chat_agent.chat("Hallo", agent=agent2, chat_model=writer2)
    assert "Wissen des Modells" not in first["text"]
    monkeypatch.setattr(config, "IMAGE_BACKEND", "mock")
    result = chat_agent.chat("Male bitte ein Bild vom Firmenwagen", agent=scripted_agent(), chat_model=None)
    assert "internes Wissen" not in result["text"] and "Bild" in result["text"]


def test_quellen_fusszeile_wird_nicht_doppelt_angehaengt(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    dok = "[Quelle: reisekosten.md, Seite 3]\nFrühstück 6 Euro."
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: dok)
    # der Writer listet die Quellen schon selbst auf
    writer = ScriptedModel(responses=[AIMessage(content="6 Euro.\n\nQuellen: reisekosten.md, Seite 3")])
    result = chat_agent.chat("Frühstück?", agent=_antwort_agent(["6 Euro."]), chat_model=writer)
    assert result["text"].count("Quellen:") == 1

    # nennt die Antwort die Datei (ohne eigene Auflistung), hängt der Agent die Quelle an
    chat_agent._histories.clear()
    writer2 = ScriptedModel(responses=[AIMessage(content="6 Euro laut reisekosten.")])
    result = chat_agent.chat("Frühstück?", agent=_antwort_agent(["6 Euro."]), chat_model=writer2)
    assert "Quellen: reisekosten.md, Seite 3" in result["text"] and "Wissen des Modells" not in result["text"]
    # Antwort ohne Quellenangabe und ohne Treffer-Verwendung: Hinweis auf internes Wissen
    chat_agent._histories.clear()
    writer3 = ScriptedModel(responses=[AIMessage(content="Keine Ahnung.")])
    result = chat_agent.chat("Frühstück?", agent=_antwort_agent(["6 Euro."]), chat_model=writer3)
    assert "Wissen des Modells" in result["text"] and "Quellen:" not in result["text"]


def test_quellen_auch_ohne_genannten_dateinamen(workspace, vector_store, monkeypatch):
    """Antworten, die erkennbar aus einem Treffer geschrieben sind, nennen die Quelle — auch wenn das
    Modell die Datei nicht selbst nennt (kleine Modelle vergessen das oft)."""
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    dok = ("[Quelle: reisekosten.md, Seite 3]\n"
           "Frühstückspauschale, Übernachtungspauschale und Fahrtkosten werden erstattet.\n"
           "Der Betrag richtet sich nach dem Reiseziel und der Abrechnung erfolgt monatlich.")
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: dok)
    writer = ScriptedModel(responses=[AIMessage(
        content="Erstattet werden Frühstückspauschale, Übernachtungspauschale und Fahrtkosten. "
                "Der Betrag richtet sich nach dem Reiseziel, Abrechnung erfolgt monatlich.")])
    result = chat_agent.chat("Was wird erstattet?", agent=_antwort_agent(["Entwurf."]), chat_model=writer)
    assert "Quellen: reisekosten.md, Seite 3" in result["text"] and "Wissen des Modells" not in result["text"]

    # kaum Übereinstimmung und keine genannte Datei: der Treffer ist keine Quelle der Antwort
    chat_agent._histories.clear()
    writer2 = ScriptedModel(responses=[AIMessage(content="Das steht in keinem Dokument, frag die Buchhaltung.")])
    result = chat_agent.chat("Was wird erstattet?", agent=_antwort_agent(["Entwurf."]), chat_model=writer2)
    assert "Quellen:" not in result["text"] and "Wissen des Modells" in result["text"]


def test_dichte_treffer_unter_der_schwelle_kommen_nicht_in_den_prompt(monkeypatch):
    """Embedding-Treffer unter RETRIEVAL_MIN_SCORE sind unpassend und fliegen raus."""
    from langchain_core.documents import Document

    from rag_chatpipline import knowledge_base as kb

    class FakeStore:
        def similarity_search_with_score(self, query, k):
            return [(Document(page_content="passend"), 0.9), (Document(page_content="rauschen"), 0.5)][:k]

    store = FakeStore()
    monkeypatch.setattr(config, "RETRIEVAL_MIN_SCORE", 0.72)
    treffer = kb._dichte_treffer(store, "frage", k=5)
    assert [d.page_content for d in treffer] == ["passend"]
    monkeypatch.setattr(config, "RETRIEVAL_MIN_SCORE", 0.0)  # Schwelle aus: alles durchlassen
    assert len(kb._dichte_treffer(store, "frage", k=5)) == 2


def test_neue_chunk_groesse_liesst_dokumente_neu_ein(workspace, vector_store):
    """Andere CHUNK_SIZE: Dokumente werden einmal neu zerteilt, fehlende Dateien aufgeräumt."""
    from rag_chatpipline import app_settings
    from rag_chatpipline import knowledge_base as kb

    kb._vector_store = vector_store
    doc = config.DOCUMENTS_DIR / "notiz.txt"
    doc.write_text("Kaffeemaschine 8 Uhr.", encoding="utf-8")
    kb.ingest_file(doc)
    schluessel = f"chunk_size:{vector_store.collection_name}"
    app_settings.put(schluessel, 800)  # alter Zustand: andere Chunk-Größe

    kb._bei_geaenderter_chunk_groesse_neu_einlesen(vector_store)
    assert app_settings.get(schluessel) == config.CHUNK_SIZE
    assert set(kb.list_sources(vector_store)) == {"notiz.txt"}  # noch da, neu zerteilt

    (config.DOCUMENTS_DIR / "notiz.txt").unlink()
    app_settings.put(schluessel, 800)  # wieder andere Größe: diesmal räumt der Lauf die Leiche auf
    kb._bei_geaenderter_chunk_groesse_neu_einlesen(vector_store)
    assert kb.list_sources(vector_store) == {}


def test_modell_fallback_und_denken(monkeypatch):
    """Ist das gewählte Modell nicht installiert, nimmt der Chat das beste Installierte mit der Fähigkeit;
    das Denken schaltet sich je nach Fähigkeit des Modells ein oder aus."""
    from rag_chatpipline import ollama_models

    local = {"granite4.1:3b": ["completion", "tools"], "qwen3.5:2b": ["completion", "tools", "thinking"]}
    monkeypatch.setattr(ollama_models, "local_models", lambda: local)
    monkeypatch.setattr(ollama_models, "cloud_models", lambda: {})
    monkeypatch.setattr(chat_agent.knowledge_base, "require_ollama_model", lambda name: None)
    monkeypatch.setattr(config, "AGENT_REASONING", None)

    import langchain_ollama

    bausteine = {}

    class Aufzeichner(langchain_ollama.ChatOllama):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            bausteine.update(kwargs)

    monkeypatch.setattr(langchain_ollama, "ChatOllama", Aufzeichner)
    chat_agent.build_agent(model_name="gibt-es-nicht")
    assert bausteine["model"] == "granite4.1:3b"  # alphabetisch erstes installiertes Modell mit Tools
    assert bausteine["temperature"] == 0.1 and bausteine["num_ctx"] == config.NUM_CTX
    assert bausteine["reasoning"] is False  # granite meldet keine thinking-Fähigkeit

    writer = chat_agent.build_chat_model("qwen3.5:2b", "granite4.1:3b")
    assert writer.temperature == 0.3 and writer.reasoning is True  # qwen kann denken, Writer bleibt wärmer

    monkeypatch.setattr(ollama_models, "local_models", lambda: {})  # Ollama weg: Namen unverändert
    monkeypatch.setattr(ollama_models, "cloud_models", lambda: {})
    assert chat_agent._verfuegbares_modell("gibt-es-nicht", "tools") == "gibt-es-nicht"
    monkeypatch.setattr(config, "AGENT_REASONING", True)  # erzwingt das Denken für jedes Modell
    assert chat_agent._denkt_das_modell("granite4.1:3b") is True


def test_cloud_modell_bleibt_erhalten_und_ersatz_kommt_nie_aus_cloud(monkeypatch):
    """Ein getragener Cloud-Modellname bleibt unverändert; als Ersatz kommen nur lokale Modelle infrage."""
    from rag_chatpipline import ollama_models

    lokal = {"granite4.1:3b": ["completion", "tools"]}
    cloud = {"cloud:120b": ["completion", "tools"]}
    monkeypatch.setattr(ollama_models, "local_models", lambda: lokal)
    monkeypatch.setattr(ollama_models, "cloud_models", lambda: cloud)

    # Cloud-Modell ist bei Ollama eingetragen: Name bleibt, auch für die Fähigkeit tools
    assert chat_agent._verfuegbares_modell("cloud:120b", "tools") == "cloud:120b"
    # Unbekannter Name: Ersatz aus den lokalen Modellen, nie aus Cloud
    assert chat_agent._verfuegbares_modell("weg:7b", "tools") == "granite4.1:3b"


def test_ersatz_bleibt_unveraendert_wenn_nur_cloud_die_faehigkeit_hat(monkeypatch):
    """Kann nur ein Cloud-Modell tools, wird kein Cloud-Modell als Ersatz genommen: Name bleibt."""
    from rag_chatpipline import ollama_models

    monkeypatch.setattr(ollama_models, "local_models", lambda: {"klein:2b": ["completion"]})
    monkeypatch.setattr(ollama_models, "cloud_models", lambda: {"cloud:120b": ["completion", "tools"]})
    assert chat_agent._verfuegbares_modell("weg:7b", "tools") == "weg:7b"


def test_denken_kommt_auch_von_cloud_modellen(monkeypatch):
    from rag_chatpipline import ollama_models

    monkeypatch.setattr(ollama_models, "local_models", lambda: {"granite4.1:3b": ["completion", "tools"]})
    monkeypatch.setattr(ollama_models, "cloud_models", lambda: {"cloud:120b": ["completion", "tools", "thinking"]})
    monkeypatch.setattr(config, "AGENT_REASONING", None)

    assert chat_agent._denkt_das_modell("cloud:120b") is True   # thinking-Fähigkeit vom Cloud-Modell
    assert chat_agent._denkt_das_modell("granite4.1:3b") is False
    assert chat_agent._denkt_das_modell("unbekannt:1b") is False


def test_writer_prompt_hat_ein_beispiel_zum_zitieren():
    """Kleine Modelle brauchen ein Beispiel: Quelle nennen, kurz antworten."""
    assert "Beispiel" in chat_agent.CHAT_PROMPT
    assert "Quelle: reisekosten.md, Seite 3" in chat_agent.CHAT_PROMPT
    assert "Rückfragen" in chat_agent.CHAT_PROMPT  # Verlauf bleibt eine Kernanweisung
