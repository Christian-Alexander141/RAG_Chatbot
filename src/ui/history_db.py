"""SQLite-Speicher für die Chat-Historie von Chainlit (Seitenleiste mit alten Chats)."""
import json
import sqlite3
from pathlib import Path

from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

from rag_chatpipline import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    "id" TEXT PRIMARY KEY, "identifier" TEXT NOT NULL UNIQUE, "metadata" TEXT NOT NULL, "createdAt" TEXT
);
CREATE TABLE IF NOT EXISTS threads (
    "id" TEXT PRIMARY KEY, "createdAt" TEXT, "name" TEXT, "userId" TEXT, "userIdentifier" TEXT,
    "tags" TEXT, "metadata" TEXT
);
CREATE TABLE IF NOT EXISTS steps (
    "id" TEXT PRIMARY KEY, "name" TEXT NOT NULL, "type" TEXT NOT NULL, "threadId" TEXT NOT NULL,
    "parentId" TEXT, "streaming" INTEGER NOT NULL, "waitForAnswer" INTEGER, "isError" INTEGER,
    "metadata" TEXT, "tags" TEXT, "input" TEXT, "output" TEXT, "createdAt" TEXT, "command" TEXT,
    "start" TEXT, "end" TEXT, "generation" TEXT, "showInput" TEXT, "language" TEXT, "indent" INTEGER,
    "defaultOpen" INTEGER, "autoCollapse" INTEGER, "icon" TEXT, "modes" TEXT
);
CREATE TABLE IF NOT EXISTS elements (
    "id" TEXT PRIMARY KEY, "threadId" TEXT, "type" TEXT, "chainlitKey" TEXT, "url" TEXT, "objectKey" TEXT,
    "name" TEXT NOT NULL, "display" TEXT, "size" TEXT, "language" TEXT, "page" INTEGER, "autoPlay" INTEGER,
    "playerConfig" TEXT, "forId" TEXT, "mime" TEXT, "props" TEXT
);
CREATE TABLE IF NOT EXISTS feedbacks (
    "id" TEXT PRIMARY KEY, "forId" TEXT NOT NULL, "threadId" TEXT NOT NULL, "value" INTEGER NOT NULL, "comment" TEXT
);
"""

DB_PATH = config.MEMORY_DIR / "chainlit.db"


def _fehlende_spalten_nachziehen(connection: sqlite3.Connection) -> None:
    """Bestehende Datenbanken kennen neuere Spalten noch nicht (z. B. „modes“ seit Chainlit 2.12):
    CREATE TABLE IF NOT EXISTS ändert eine bestehende Tabelle nicht, deshalb wird hier nachgezogen.
    Sonst scheitert jeder Insert mit „table steps has no column named modes“."""
    spalten = {row[1] for row in connection.execute('PRAGMA table_info("steps")')}
    if "modes" not in spalten:
        connection.execute('ALTER TABLE steps ADD COLUMN "modes" TEXT')


class DataLayer(SQLAlchemyDataLayer):
    """Chainlit legt die Modes einer Nachricht als dict in den Step; SQLite kann dicts nicht binden.
    Wir serialisieren sie zu JSON, bevor der Insert gebaut wird. Beim Lesen mappt Chainlit die Felder
    ohnehin explizit (ohne modes), die Spalte stört dort also nicht."""

    async def create_step(self, step_dict):
        modes = step_dict.get("modes")
        if isinstance(modes, dict):
            step_dict = {**step_dict, "modes": json.dumps(modes, ensure_ascii=False)}
        await super().create_step(step_dict)


def create_data_layer() -> SQLAlchemyDataLayer:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as connection:
        connection.executescript(SCHEMA)
        _fehlende_spalten_nachziehen(connection)
    return DataLayer(conninfo=f"sqlite+aiosqlite:///{DB_PATH}")
