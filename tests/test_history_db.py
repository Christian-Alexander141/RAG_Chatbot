import asyncio
import json
import sqlite3
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ui"))

import history_db  # noqa: E402


@pytest.fixture(autouse=True)
def chainlit_kontext():
    """Der queue_until_user_message-Wrapper von Chainlit liest context.session; ohne Session wird
    sofort ausgeführt. Setzt einen minimalen Kontext für die Dauer des Tests."""
    from chainlit.context import context_var

    token = context_var.set(types.SimpleNamespace(session=None))
    yield
    context_var.reset(token)


def test_bestehende_datenbank_ohne_modes_spalte_wird_migriert(tmp_path, monkeypatch):
    """Chainlit 2.12 schreibt die Modes einer Nachricht in die steps-Tabelle. Eine Datenbank aus der
    Zeit davor hat die Spalte nicht: der Insert scheiterte mit „table steps has no column named modes“."""
    monkeypatch.setattr(history_db, "DB_PATH", tmp_path / "chainlit.db")
    with sqlite3.connect(history_db.DB_PATH) as connection:
        # Alter Stand: steps wie im Schema vor Chainlit 2.12, also ohne modes-Spalte
        # (CREATE TABLE IF NOT EXISTS lässt eine bestehende Tabelle unverändert)
        connection.execute("""CREATE TABLE steps (
            "id" TEXT PRIMARY KEY, "name" TEXT NOT NULL, "type" TEXT NOT NULL, "threadId" TEXT NOT NULL,
            "parentId" TEXT, "streaming" INTEGER NOT NULL, "waitForAnswer" INTEGER, "isError" INTEGER,
            "metadata" TEXT, "tags" TEXT, "input" TEXT, "output" TEXT, "createdAt" TEXT, "command" TEXT,
            "start" TEXT, "end" TEXT, "generation" TEXT, "showInput" TEXT, "language" TEXT, "indent" INTEGER,
            "defaultOpen" INTEGER, "autoCollapse" INTEGER, "icon" TEXT)""")

    layer = history_db.create_data_layer()

    with sqlite3.connect(history_db.DB_PATH) as connection:
        spalten = {row[1] for row in connection.execute('PRAGMA table_info("steps")')}
    assert "modes" in spalten  # migriert

    # Der Insert, der vorher scheiterte: user_message mit Modes als dict
    asyncio.run(layer.create_step({
        "id": "s1", "threadId": "t1", "name": "lokal", "type": "user_message",
        "output": "ich suche einen job", "createdAt": "2026-12-17T21:21:42Z",
        "streaming": False, "modes": {"firmenwissen": "aus"},
    }))

    with sqlite3.connect(history_db.DB_PATH) as connection:
        row = connection.execute('SELECT "output", "modes" FROM steps WHERE "id" = "s1"').fetchone()
    assert row[0] == "ich suche einen job"
    assert json.loads(row[1]) == {"firmenwissen": "aus"}  # als JSON serialisiert, nicht als dict


def test_neue_datenbank_hat_modes_spalte_und_insert_funktioniert(tmp_path, monkeypatch):
    monkeypatch.setattr(history_db, "DB_PATH", tmp_path / "chainlit.db")
    layer = history_db.create_data_layer()
    asyncio.run(layer.create_step({
        "id": "s2", "threadId": "t2", "name": "lokal", "type": "user_message",
        "output": "hallo", "createdAt": "2026-12-17T21:21:42Z",
        "streaming": False, "modes": {"firmenwissen": "an"},
    }))
    with sqlite3.connect(history_db.DB_PATH) as connection:
        row = connection.execute('SELECT "modes" FROM steps WHERE "id" = "s2"').fetchone()
    assert json.loads(row[0]) == {"firmenwissen": "an"}
