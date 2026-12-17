import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from Agents import chat_agent
from Agents.models import ModelChoice
from rag_chatpipline import api_server, config, ollama_models

KOMPLEX = "Vergleiche die Reisekostenrichtlinie mit der Homeoffice-Regelung und begründe, welche strenger ist."
SEHR_KOMPLEX = ("Schreibe ein Python-Skript, das die Umsätze aus der CSV einliest, und erkläre Schritt für "
                "Schritt, wie es funktioniert. Welche Fehler können auftreten? Wie teste ich es?")

LOKAL = {"klein:2b": ["completion", "tools"], "gross:30b": ["completion", "tools"]}
SIZES = {"klein:2b": 2.0, "gross:30b": 30.0}
CLOUD = {"cloud:120b": ["completion", "tools"]}
CLOUD_SIZES = {**SIZES, "cloud:120b": 120.0}


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted_agent(*entwuerfe):
    return chat_agent.build_agent(
        model=ScriptedModel(responses=[AIMessage(content=t) for t in entwuerfe]))


@pytest.fixture(autouse=True)
def router_modelle(monkeypatch):
    """Ollama per Fake: ein kleines und ein großes lokales Modell, ein Cloud-Modell."""
    monkeypatch.setattr(ollama_models, "local_models", lambda: dict(LOKAL))
    monkeypatch.setattr(ollama_models, "cloud_models", lambda: dict(CLOUD))
    monkeypatch.setattr(ollama_models, "parameter_sizes", lambda: dict(CLOUD_SIZES))
    monkeypatch.setattr(config, "ROUTER_SMALL_MODEL", "")
    monkeypatch.setattr(config, "ROUTER_LARGE_MODEL", "")
    monkeypatch.setattr(config, "ROUTER_CLOUD_MODEL", "")
    monkeypatch.setattr(config, "ROUTER_SMALL_MAX_B", 4.0)


@pytest.fixture(autouse=True)
def no_real_chat_model(monkeypatch):
    """Tests laden nie echte Ollama-Modelle; ohne Chat-Modell antwortet der Agent direkt."""
    monkeypatch.setattr(chat_agent, "get_chat_model", lambda *args, **kwargs: None)


@pytest.fixture
def aufzeichnende_modellwahl(monkeypatch):
    """Ersetzt get_agent/get_chat_model durch Fakes, die die Modellnamen aufzeichnen."""
    aufrufe = []
    agent = scripted_agent("Antwort vom Agenten.")

    def fake_get_agent(*args, **kwargs):
        name = args[0] if args else kwargs.get("model_name")
        aufrufe.append(("agent", name))
        return agent

    def fake_get_chat_model(name=None, agent_name=None):
        aufrufe.append(("chat", name, agent_name))
        return None  # ohne Writer antwortet der Agent selbst

    monkeypatch.setattr(chat_agent, "get_agent", fake_get_agent)
    monkeypatch.setattr(chat_agent, "get_chat_model", fake_get_chat_model)
    return aufrufe, agent


def test_auto_models_routet_komplexe_frage_aufs_grosse_modell(workspace, vector_store, monkeypatch,
                                                              aufzeichnende_modellwahl):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    aufrufe, _ = aufzeichnende_modellwahl

    events = list(chat_agent.chat_stream(KOMPLEX, auto_models=True, cloud=False))
    kinds = [e["event"] for e in events]

    routing = next(e for e in events if e["event"] == "routing")
    assert kinds.index("routing") < kinds.index("agent_start")
    assert routing["stufe"] == "komplex" and routing["ziel"] == "gross"
    assert routing["agent"] == "gross:30b" and routing["chat"] == "gross:30b"
    assert routing["gruende"] == ["Analyse"] and routing["hinweis"] == ""
    assert ("agent", "gross:30b") in aufrufe and ("chat", "gross:30b", "gross:30b") in aufrufe
    assert events[-1]["result"]["model"] == "gross:30b" and events[-1]["result"]["stufe"] == "komplex"


def test_auto_models_einfache_frage_an_kleines_modell(workspace, vector_store, monkeypatch,
                                                       aufzeichnende_modellwahl):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    aufrufe, _ = aufzeichnende_modellwahl

    events = list(chat_agent.chat_stream("Hallo!", auto_models=True))
    routing = next(e for e in events if e["event"] == "routing")
    assert routing["ziel"] == "klein" and routing["stufe"] == "einfach"
    assert ("agent", "klein:2b") in aufrufe
    assert events[-1]["result"]["model"] == "klein:2b" and events[-1]["result"]["stufe"] == "einfach"


def test_ohne_auto_models_kein_routing_ereignis(workspace, vector_store, monkeypatch, aufzeichnende_modellwahl):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    aufrufe, _ = aufzeichnende_modellwahl
    models = ModelChoice("chat-x", "agent-x", "prompt-x", "bild-x")

    events = list(chat_agent.chat_stream(KOMPLEX, models=models, auto_models=False))
    kinds = [e["event"] for e in events]
    assert "routing" not in kinds
    assert aufrufe == [("agent", "agent-x"), ("chat", "chat-x", "agent-x")]
    assert events[-1]["result"]["stufe"] == "" and events[-1]["result"]["model"] == "agent-x"


def test_expliziter_agent_hat_vorrang_vor_dem_router(workspace, vector_store, monkeypatch,
                                                     aufzeichnende_modellwahl):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    aufrufe, agent = aufzeichnende_modellwahl
    eigener = scripted_agent("Eigener Agent.")

    events = list(chat_agent.chat_stream(KOMPLEX, agent=eigener, auto_models=True))
    assert next(e for e in events if e["event"] == "routing")["agent"] == "gross:30b"
    assert all(a[0] != "agent" for a in aufrufe)  # get_agent nicht neu aufgerufen: der explizite Agent gilt
    assert events[-1]["result"]["text"].startswith("Eigener Agent.")  # plus Herkunftszeile


def test_bildwunsch_mit_auto_models_ohne_routing(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_BACKEND", "mock")
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    agent = scripted_agent("unbenutzt")
    events = list(chat_agent.chat_stream("Erstelle ein Bild von einer Katze", agent=agent, auto_models=True))
    kinds = [e["event"] for e in events]
    assert "routing" not in kinds and "image_agent_start" in kinds
    assert events[-1]["result"]["stufe"] == "" and events[-1]["result"]["model"] == config.AGENT_MODEL
    assert len(events[-1]["result"]["images"]) == 1


def test_dokumentanfrage_mit_auto_models_ohne_routing(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "_find_documents", lambda m: ["reisekosten.md"])
    agent = scripted_agent("unbenutzt")
    events = list(chat_agent.chat_stream("Gib mir die Reisekostenrichtlinie", agent=agent, auto_models=True))
    kinds = [e["event"] for e in events]
    assert "routing" not in kinds and "lookup_start" in kinds
    assert events[-1]["result"]["stufe"] == "" and events[-1]["result"]["model"] == ""


def test_verlauf_bleibt_ueber_modellwechsel_erhalten(workspace, vector_store, monkeypatch,
                                                     aufzeichnende_modellwahl):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    aufrufe, _ = aufzeichnende_modellwahl
    monkeypatch.setattr(chat_agent, "get_chat_model", lambda *a, **k: None)

    first = chat_agent.chat("Hallo!", auto_models=True)
    second = chat_agent.chat(KOMPLEX, chat_id=first["chat_id"], auto_models=True)
    assert first["model"] == "klein:2b" and second["model"] == "gross:30b"
    verlauf = chat_agent._histories[first["chat_id"]]
    assert len(verlauf) == 4  # beide Frage-Antwort-Paare liegen im Verlauf, trotz Modellwechsel
    assert ("agent", "klein:2b") in aufrufe and ("agent", "gross:30b") in aufrufe


def test_api_gibt_model_und_stufe_und_uebergibt_cloud_false(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(api_server.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    monkeypatch.setattr(chat_agent, "get_agent",
                        lambda *a, **k: scripted_agent("API-Antwort."))
    monkeypatch.setattr(chat_agent, "get_chat_model", lambda *a, **k: None)

    aufgezeichnet = {}
    echtes_chat = chat_agent.chat

    def chat_spy(message, chat_id=None, **kwargs):
        aufgezeichnet.clear()
        aufgezeichnet.update(kwargs)
        return echtes_chat(message, chat_id, **kwargs)

    monkeypatch.setattr(chat_agent, "chat", chat_spy)
    client = TestClient(api_server.app)

    reply = client.post("/chat", json={"message": "Hallo!"}).json()
    assert reply["model"] == "klein:2b" and reply["stufe"] == "einfach"
    assert aufgezeichnet.get("auto_models") is True and aufgezeichnet.get("cloud") is False

    reply2 = client.post("/chat", json={"message": KOMPLEX, "autoModels": False}).json()
    assert aufgezeichnet.get("auto_models") is False
    assert reply2["stufe"] == "" and reply2["model"] == config.AGENT_MODEL


class AufzeichnenderChatOllama(FakeMessagesListChatModel):
    """Ersatz für langchain_ollama.ChatOllama: zeichnet die Bau-Argumente auf, antwortet ohne Netzwerk."""

    kwargs_liste: list = []

    def __init__(self, **kwargs):
        type(self).kwargs_liste.append(kwargs)
        super().__init__(responses=[AIMessage(content="Antwort vom Modell.")])

    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def chatollama_aufzeichner(monkeypatch):
    import langchain_ollama

    AufzeichnenderChatOllama.kwargs_liste = []
    monkeypatch.setattr(langchain_ollama, "ChatOllama", AufzeichnenderChatOllama)
    monkeypatch.setattr(chat_agent.knowledge_base, "require_ollama_model", lambda name: None)
    return AufzeichnenderChatOllama.kwargs_liste


def test_ende_zu_ende_router_baut_chatollama_mit_cloud_modell(workspace, vector_store, monkeypatch,
                                                              chatollama_aufzeichner):
    """Ohne Fake für get_agent: mit cloud=True landet der Cloud-Modellname im gebauten ChatOllama,
    mit cloud=False nie."""
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    monkeypatch.setattr(chat_agent, "_find_documents", lambda m: [])
    monkeypatch.setattr(chat_agent.feedback, "log_luecke", lambda frage: None)
    monkeypatch.setattr(ollama_models, "local_models", lambda: {"klein:2b": ["completion", "tools"]})
    monkeypatch.setattr(ollama_models, "cloud_models", lambda: {"cloud:120b": ["completion", "tools"]})
    monkeypatch.setattr(ollama_models, "parameter_sizes", lambda: {"klein:2b": 2.0, "cloud:120b": 120.0})

    chat_agent._agents.clear()
    chat_agent._chat_models.clear()
    try:
        events = list(chat_agent.chat_stream(SEHR_KOMPLEX, auto_models=True, cloud=True))
        routing = next(e for e in events if e["event"] == "routing")
        assert routing["ziel"] == "cloud" and routing["agent"] == "cloud:120b" and routing["chat"] == "cloud:120b"
        assert [k["model"] for k in chatollama_aufzeichner] == ["cloud:120b"]
        assert events[-1]["result"]["model"] == "cloud:120b" and events[-1]["result"]["stufe"] == "sehr_komplex"

        # ohne Cloud-Erlaubnis wird nie ein ChatOllama mit Cloud-Namen gebaut
        chatollama_aufzeichner.clear()
        chat_agent._agents.clear()
        chat_agent._chat_models.clear()
        events = list(chat_agent.chat_stream(SEHR_KOMPLEX, auto_models=True, cloud=False))
        routing = next(e for e in events if e["event"] == "routing")
        assert routing["ziel"] == "klein"  # kein großes lokales Modell, Cloud nicht erlaubt
        assert [k["model"] for k in chatollama_aufzeichner] == ["klein:2b"]
        assert all(k["model"] != "cloud:120b" for k in chatollama_aufzeichner)
    finally:
        chat_agent._agents.clear()
        chat_agent._chat_models.clear()
