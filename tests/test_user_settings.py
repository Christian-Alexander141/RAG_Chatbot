import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ui"))

import user_settings  # noqa: E402
from Agents import models  # noqa: E402
from Agents.models import ModelChoice  # noqa: E402
from rag_chatpipline import config, ollama_models  # noqa: E402


def test_settings_are_saved_per_user(monkeypatch, tmp_path):
    monkeypatch.setattr(user_settings, "SETTINGS_FILE", tmp_path / "user_settings.json")
    user_settings.save("anna", ModelChoice("chat-a", "agent-a", "prompt-a", "bild-a"))
    user_settings.save("ben", ModelChoice("chat-b", "agent-b", "prompt-b", "bild-b"))
    assert user_settings.load("anna")["chat"] == "chat-a"
    assert user_settings.load("ben")["image"] == "bild-b"
    assert user_settings.load("neu") == {}


def test_resolve_falls_back_when_model_is_gone(monkeypatch):
    monkeypatch.setattr(config, "CHAT_MODEL", "standard-chat")
    available = {"chat": ["mistral:7b", "standard-chat"], "agent": ["qwen3.5:2b"], "image_prompt": [], "image": []}
    choice = user_settings.resolve({"chat": "geloescht:1b", "agent": "geloescht:1b"}, available)
    assert choice.chat == "standard-chat"  # gespeichertes fehlt: Standard
    assert choice.agent == "qwen3.5:2b"  # Standard fehlt auch: erstes verfügbares
    assert choice.image == config.FLUX_MODEL_DIR.name  # keine Liste: Standard bleibt


def test_language_models_are_sorted_by_capability_without_cloud_models(monkeypatch):
    tags = {"models": [
        {"name": "qwen3.5:2b"}, {"name": "mistral:7b"}, {"name": "granite-embedding:278m"},
        {"name": "gpt-oss:120b-cloud", "remote_host": "https://ollama.com:443"},
    ]}
    caps = {"qwen3.5:2b": ["completion", "tools"], "mistral:7b": ["completion"], "granite-embedding:278m": ["embedding"]}
    monkeypatch.setattr(ollama_models, "_ollama",
                        lambda path, payload=None: tags if path == "/api/tags" else {"capabilities": caps[payload["model"]]})
    assert models.language_models() == {
        "chat": ["mistral:7b", "qwen3.5:2b"], "tools": ["qwen3.5:2b"], "embedding": ["granite-embedding:278m"],
    }


def test_language_models_without_ollama(monkeypatch):
    def offline(*args, **kwargs):
        raise ConnectionError("aus")

    monkeypatch.setattr(ollama_models, "_ollama", offline)
    assert models.language_models() == {"chat": [], "tools": [], "embedding": []}


def test_cloud_models_only_on_request_and_never_for_embeddings(monkeypatch):
    tags = {"models": [
        {"name": "qwen3.5:2b"}, {"name": "granite-embedding:278m"},
        {"name": "gpt-oss:120b-cloud", "remote_host": "https://ollama.com:443"},
        {"name": "embed-cloud", "remote_host": "https://ollama.com:443"},
    ]}
    caps = {"qwen3.5:2b": ["completion", "tools"], "granite-embedding:278m": ["embedding"],
            "gpt-oss:120b-cloud": ["completion", "tools"], "embed-cloud": ["embedding"]}
    monkeypatch.setattr(ollama_models, "_ollama",
                        lambda path, payload=None: tags if path == "/api/tags" else {"capabilities": caps[payload["model"]]})
    assert "gpt-oss:120b-cloud" not in models.language_models()["chat"]
    admin = models.language_models(include_cloud=True)
    assert admin["chat"] == admin["tools"] == ["gpt-oss:120b-cloud", "qwen3.5:2b"]
    assert admin["embedding"] == ["granite-embedding:278m"]  # sonst gingen alle Dokumente an fremde Server


def test_validated_keeps_only_offered_models():
    current = ModelChoice("mistral:7b", "qwen3.5:2b", "qwen3.5:2b", "FLUX.2-klein-4B")
    available = {"chat": ["mistral:7b", "qwen3.5:9b"], "agent": ["qwen3.5:2b"], "image_prompt": ["mistral:7b"],
                 "image": [], "video": []}
    # Gefälscht: Cloud-Modell und unbekanntes Bildmodell, obwohl nicht angeboten
    settings = {"chat": "qwen3.5:9b", "agent": "gpt-oss:120b-cloud", "image_prompt": "", "image": "anderes-bild"}
    choice = user_settings.validated(settings, available, current)
    assert choice == ModelChoice("qwen3.5:9b", "qwen3.5:2b", "qwen3.5:2b", "FLUX.2-klein-4B", current.video)


def test_a_broken_model_does_not_hide_the_others(monkeypatch):
    tags = {"models": [{"name": "qwen3.5:2b"}, {"name": "alt-cloud", "remote_host": "https://ollama.com:443"},
                       {"name": "gpt-oss:120b-cloud", "remote_host": "https://ollama.com:443"}]}

    def ollama(path, payload=None):
        if path == "/api/tags":
            return tags
        if payload["model"] == "alt-cloud":
            raise OSError("HTTP Error 410: Gone")  # Cloud-Modell gibt es nicht mehr
        return {"capabilities": ["completion"]}

    monkeypatch.setattr(ollama_models, "_ollama", ollama)
    assert models.language_models(include_cloud=True)["chat"] == ["gpt-oss:120b-cloud", "qwen3.5:2b"]


def test_cloud_models_schalter_ist_pro_nutzer_gespeichert(monkeypatch, tmp_path):
    """Cloud-Modelle sind aus, bis der Nutzer den Schalter umlegt — und die Wahl bleibt beim Speichern."""
    monkeypatch.setattr(user_settings, "SETTINGS_FILE", tmp_path / "user_settings.json")
    assert user_settings.cloud("anna") is False  # Standard: aus

    user_settings.set_cloud("anna", True)
    assert user_settings.cloud("anna") is True and user_settings.cloud("ben") is False  # je Nutzer

    user_settings.save("anna", ModelChoice("chat-a", "agent-a", "prompt-a", "bild-a"))
    assert user_settings.cloud("anna") is True  # Modellwahl wirft den Schalter nicht weg
    assert user_settings.load("anna")["chat"] == "chat-a"

    user_settings.set_cloud("anna", False)
    assert user_settings.cloud("anna") is False


def test_auto_models_und_rag_pro_nutzer_gespeichert(monkeypatch, tmp_path):
    """Automatische Modellwahl und Firmenwissen: je Nutzer gespeichert, Defaults beim Aufruf gelesen."""
    monkeypatch.setattr(user_settings, "SETTINGS_FILE", tmp_path / "user_settings.json")
    monkeypatch.setattr(config, "ROUTER_DEFAULT", True)
    assert user_settings.auto_models("anna") is True   # Standard: ROUTER_DEFAULT
    assert user_settings.rag("anna") is True           # Standard: Firmenwissen an

    monkeypatch.setattr(config, "ROUTER_DEFAULT", False)  # wird beim Aufruf gelesen, nicht beim Import
    assert user_settings.auto_models("anna") is False

    user_settings.set_auto_models("anna", True)
    user_settings.set_rag("anna", False)
    assert user_settings.auto_models("anna") is True and user_settings.auto_models("ben") is False
    assert user_settings.rag("anna") is False and user_settings.rag("ben") is True  # je Nutzer


def test_save_und_load_lassen_auto_models_und_rag_stehen(monkeypatch, tmp_path):
    """save() einer ModelChoice behält die Schalter, load() liefert nur die ModelChoice-Felder."""
    monkeypatch.setattr(user_settings, "SETTINGS_FILE", tmp_path / "user_settings.json")
    user_settings.set_auto_models("anna", False)
    user_settings.set_rag("anna", False)

    user_settings.save("anna", ModelChoice("chat-a", "agent-a", "prompt-a", "bild-a"))

    assert user_settings.auto_models("anna") is False  # save() wirft die Schalter nicht weg
    assert user_settings.rag("anna") is False
    geladen = user_settings.load("anna")
    assert geladen == {"chat": "chat-a", "agent": "agent-a", "image_prompt": "prompt-a", "image": "bild-a",
                       "video": ""}
    assert "auto_models" not in geladen and "rag" not in geladen  # load() gibt sie nicht zurück


def test_gewaehltes_cloud_modell_faellt_zurueck_wenn_der_schalter_aus_ist(monkeypatch):
    """Schalter aus: Ein vorher gewähltes Cloud-Modell klemmt auf das erste verfügbare lokale."""
    monkeypatch.setattr(config, "CHAT_MODEL", "standard-chat")
    # noch erlaubt: Cloud-Modell bleibt gewählt
    mit_cloud = {"chat": ["granite:3b", "gpt-oss:120b-cloud"], "agent": ["qwen3.5:2b"], "image_prompt": [], "image": []}
    choice = user_settings.resolve({"chat": "gpt-oss:120b-cloud"}, mit_cloud)
    assert choice.chat == "gpt-oss:120b-cloud"
    # Schalter aus: dieselbe gespeicherte Wahl, Cloud-Modell wird nicht mehr angeboten
    ohne_cloud = {"chat": ["granite:3b"], "agent": ["qwen3.5:2b"], "image_prompt": [], "image": []}
    choice = user_settings.resolve({"chat": "gpt-oss:120b-cloud"}, ohne_cloud)
    assert choice.chat == "granite:3b"
