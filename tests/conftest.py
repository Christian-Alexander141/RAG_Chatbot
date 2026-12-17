import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_chatpipline import config  # noqa: E402


@pytest.fixture(autouse=True)
def ollama_cache_leeren():
    """Jeder Test startet mit leerem Ollama-Cache, damit keine /api/tags-Ergebnisse des Vortests sichtbar sind."""
    from rag_chatpipline import ollama_models

    ollama_models.reset_cache()


@pytest.fixture(autouse=True)
def no_prompt_model(monkeypatch):
    """Der Bild-Agent fragt in Tests kein echtes Ollama-Modell; der Bildwunsch geht unverändert weiter."""
    from Agents import image_agent

    monkeypatch.setattr(image_agent, "get_prompt_model", lambda name=None: None)


@pytest.fixture(autouse=True)
def no_user_networks(tmp_path, monkeypatch):
    """Tests sehen nie die echten Netze unter networks/, nur die, die ein Test selbst anlegt."""
    from Agents import neural_networks

    monkeypatch.setattr(config, "NETWORKS_DIR", tmp_path / "networks")
    neural_networks.reset()
    yield
    neural_networks.reset()


@pytest.fixture(autouse=True)
def no_user_plugins(tmp_path, monkeypatch):
    """Tests sehen nie die echten Plugins unter plugins/, nur die, die ein Test selbst anlegt.
    An/Aus liegt in memory/app_settings.json — auch das geht an das Testverzeichnis."""
    from Agents import plugins

    monkeypatch.setattr(config, "PLUGINS_DIR", tmp_path / "plugins")
    monkeypatch.setattr(config, "MEMORY_DIR", tmp_path / "memory")
    plugins.reset()
    yield
    plugins.reset()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Isolierter Workspace, damit Tests nie echte Daten anfassen."""
    root = tmp_path / "workspace"
    monkeypatch.setattr(config, "WORKSPACE_DIR", root)
    monkeypatch.setattr(config, "DOCUMENTS_DIR", root / "Dateien")
    monkeypatch.setattr(config, "IMAGES_DIR", root / "AIbilder")
    monkeypatch.setattr(config, "VIDEOS_DIR", root / "AIvideos")
    monkeypatch.setattr(config, "UPLOADS_DIR", root / "Uploads")
    monkeypatch.setattr(config, "MEMORY_DIR", tmp_path / "memory")
    config.ensure_dirs()
    return root


@pytest.fixture
def vector_store(monkeypatch):
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_qdrant import QdrantVectorStore
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    # Die Relevanz-Schwelle ist für echte Embedding-Modelle kalibriert; Fake-Embeddings haben
    # andere Ähnlichkeitswerte — in Tests gilt jeder Treffer.
    monkeypatch.setattr(config, "RETRIEVAL_MIN_SCORE", 0.0)
    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config=VectorParams(size=32, distance=Distance.COSINE))
    return QdrantVectorStore(client=client, collection_name="t", embedding=DeterministicFakeEmbedding(size=32))
