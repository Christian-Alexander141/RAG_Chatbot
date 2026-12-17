"""Tools des Chat-Agenten: Wissensbasis, Dateisystem (auf den Workspace begrenzt), Bild- und Videogenerierung.

Eigene neuronale Netze kommen als weitere Tools aus neural_networks dazu (siehe docs/eigene-netze.md).
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Optional

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from rag_chatpipline import config, knowledge_base

from . import image_agent, video_agent

logger = logging.getLogger(__name__)

MAX_READ_CHARS = 20_000
MAX_NEUE_DATEIEN = 3  # write_file legt pro Anfrage höchstens so viele neue Dateien an

# Bei ausgeschaltetem Firmenwissen (Kontext rag=False) ist der Dokumentenordner für die Datei-Tools gesperrt.
FIRMENWISSEN_GESPERRT = ("Firmenwissen ist ausgeschaltet: Auf die Firmendokumente unter Dateien/ greife ich "
                         "nicht zu. Zum Nutzen im Eingabefeld „Firmenwissen an“ wählen.")
FIRMENWISSEN_DATEI_LIMIT = "Pro Anfrage lege ich höchstens 3 Dateien an. Frag bitte nach, wenn du mehr brauchst."


def _firmenwissen_aus(runtime: ToolRuntime[Any] | None) -> bool:
    """True, wenn der Zug das Firmenwissen ausgeschaltet hat (Kontext rag=False). Ohne Kontext: False."""
    return getattr(getattr(runtime, "context", None), "rag", True) is False


def _gesperrt(pfad: Path) -> bool:
    """True, wenn der aufgelöste Pfad der Dokumentenordner ist oder darin liegt."""
    documents = config.DOCUMENTS_DIR.resolve()
    return pfad == documents or documents in pfad.parents


# LangGraph führt parallele Tool-Aufrufe einer Antwort in Threads aus: Die Dateigrenze von write_file
# wird unter dieser Sperre geprüft und reserviert, sonst kommen mehrere Aufrufe gleichzeitig durch.
_schreib_lock = threading.Lock()


# === Wissensbasis ===
def retrieve_context(query: str, k: int = 4) -> str:
    """Sucht passende Textstellen und formatiert sie mit Quellenangabe. Leer, wenn nichts gefunden wurde."""
    docs = knowledge_base.search(query, k=k)
    parts = []
    for doc in docs:
        page = f", Seite {doc.metadata['page']}" if "page" in doc.metadata else ""
        parts.append(f"[Quelle: {doc.metadata.get('source', 'unbekannt')}{page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


@tool
def search_documents(query: str) -> str:
    """Durchsucht die hochgeladenen Firmendokumente (Wissensbasis) gezielt nach einem Stichwort.
    Relevante Treffer zur Nutzerfrage liegen dir bereits im Prompt vor; nutze dieses Tool nur für
    zusätzliche oder präzisere Suchen.

    Args:
        query: Suchanfrage in natürlicher Sprache.
    """
    logger.info("search_documents: %s", query)
    try:
        return retrieve_context(query) or "Keine passenden Dokumente gefunden."
    except Exception as exc:
        return f"Die Wissensbasis ist nicht verfügbar: {exc}"


# === Dateisystem (nur innerhalb von WORKSPACE_DIR) ===
def _resolve(user_path: str) -> Path:
    """Löst einen Pfad relativ zum Workspace auf und verweigert alles außerhalb (auch per ../ oder Symlink)."""
    root = config.WORKSPACE_DIR.resolve()
    full = (root / user_path).resolve()
    if full != root and root not in full.parents:
        raise PermissionError(f"Zugriff verweigert: '{user_path}' liegt außerhalb des Workspace.")
    return full


def _relative(path: Path) -> str:
    return str(path.relative_to(config.WORKSPACE_DIR.resolve())) or "."


@tool
def list_files(runtime: ToolRuntime[Any], path: str = ".") -> str:
    """Listet Dateien und Ordner eines Verzeichnisses im Workspace auf.

    Args:
        path: Verzeichnis relativ zum Workspace, z. B. "." oder "Dateien".
    """
    try:
        directory = _resolve(path)
        if not directory.is_dir():
            return f"'{path}' ist kein Verzeichnis."
        if _firmenwissen_aus(runtime) and _gesperrt(directory):
            return FIRMENWISSEN_GESPERRT
        entries = sorted(directory.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        if _firmenwissen_aus(runtime):
            # Firmendokumente bleiben bei ausgeschaltetem Firmenwissen unsichtbar.
            entries = [p for p in entries if not _gesperrt(p.resolve())]
        return "\n".join(f"{p.name}/" if p.is_dir() else p.name for p in entries) or "(leer)"
    except (PermissionError, OSError) as exc:
        return str(exc)


@tool
def read_file(path: str, runtime: ToolRuntime[Any]) -> str:
    """Liest eine Textdatei aus dem Workspace.

    Args:
        path: Dateipfad relativ zum Workspace.
    """
    try:
        file = _resolve(path)
        if _firmenwissen_aus(runtime) and _gesperrt(file):
            return FIRMENWISSEN_GESPERRT
        if not file.is_file():
            return f"'{path}' existiert nicht."
        text = file.read_text(encoding="utf-8", errors="replace")
    except (PermissionError, OSError) as exc:
        return str(exc)
    if len(text) > MAX_READ_CHARS:
        return text[:MAX_READ_CHARS] + f"\n\n[... gekürzt, {len(text) - MAX_READ_CHARS} weitere Zeichen]"
    return text


@tool
def write_file(path: str, content: str, runtime: ToolRuntime[Any], overwrite: bool = False) -> str:
    """Schreibt Text in eine Datei im Workspace. Fehlende Ordner werden angelegt.
    Bestehende Dateien werden nur mit overwrite=True überschrieben, Dokumente der Wissensbasis (Dateien/) nie.
    Pro Anfrage werden höchstens MAX_NEUE_DATEIEN neue Dateien angelegt.

    Args:
        path: Dateipfad relativ zum Workspace.
        content: Der Dateiinhalt.
        overwrite: Muss True sein, um eine vorhandene Datei zu ersetzen.
    """
    try:
        file = _resolve(path)
        if _firmenwissen_aus(runtime) and _gesperrt(file):
            return FIRMENWISSEN_GESPERRT
        documents = config.DOCUMENTS_DIR.resolve()
        if file.exists() and (file == documents or documents in file.parents):
            # Sonst ließe sich ein Dokument über den Agenten ersetzen, ohne Admin-Rechte und ohne neuen Index.
            return (f"'{path}' ist ein Dokument der Wissensbasis und wird nicht überschrieben. "
                    "Bitte unter einem anderen Namen speichern.")
        if file.exists() and not overwrite:
            return f"'{path}' existiert bereits. Mit overwrite=True überschreiben."
        neu = not file.exists()
        context = getattr(runtime, "context", None)
        reserviert = neu and getattr(context, "geschrieben", None) is not None
        if reserviert:
            with _schreib_lock:
                if context.geschrieben >= MAX_NEUE_DATEIEN:
                    return FIRMENWISSEN_DATEI_LIMIT
                context.geschrieben += 1  # Platz reservieren, bevor geschrieben wird
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(content, encoding="utf-8")
        except OSError:
            if reserviert:
                with _schreib_lock:
                    context.geschrieben -= 1  # Schreiben gescheitert: Platz wieder freigeben
            raise
    except (PermissionError, OSError) as exc:
        return str(exc)
    logger.info("write_file: %s", file)
    return f"Datei geschrieben: {_relative(file)}"


@tool
def make_directory(path: str, runtime: ToolRuntime[Any]) -> str:
    """Legt einen Ordner im Workspace an.

    Args:
        path: Ordnerpfad relativ zum Workspace.
    """
    try:
        directory = _resolve(path)
        if _firmenwissen_aus(runtime) and _gesperrt(directory):
            return FIRMENWISSEN_GESPERRT
        directory.mkdir(parents=True, exist_ok=True)
    except (PermissionError, OSError) as exc:
        return str(exc)
    return f"Ordner angelegt: {_relative(directory)}"


@tool
def search_files(pattern: str, runtime: ToolRuntime[Any]) -> str:
    """Sucht Dateien im Workspace per Glob-Muster, z. B. "*.pdf" oder "**/*.md".

    Args:
        pattern: Glob-Muster relativ zum Workspace.
    """
    root = config.WORKSPACE_DIR.resolve()
    try:
        treffer = [p for p in sorted(root.glob(pattern)) if p.resolve() == root or root in p.resolve().parents]
        if _firmenwissen_aus(runtime):
            treffer = [p for p in treffer if not _gesperrt(p.resolve())]
        matches = [_relative(p) for p in treffer]
    except (ValueError, OSError) as exc:
        return f"Ungültiges Muster: {exc}"
    return "\n".join(matches[:100]) or "Keine Treffer."


# === Bildgenerierung ===
@tool(response_format="content_and_artifact")
def generate_image(prompt: str, runtime: ToolRuntime[Any]) -> tuple[str, dict]:
    """Erzeugt ein Bild mit FLUX und zeigt es dem Nutzer im Chat an. Nutze dieses Tool, wenn der
    Nutzer ein Bild, eine Illustration oder Grafik möchte.

    Args:
        prompt: Beschreibung des gewünschten Bildes.
    """
    # Der Bild-Agent formuliert den eigentlichen FLUX-Prompt, mit den Modellen, die der Nutzer gewählt hat.
    models = getattr(runtime.context, "models", None)
    if models is None:
        return image_agent.generate(image_agent.write_prompt(prompt))
    return image_agent.generate(image_agent.write_prompt(prompt, model_name=models.image_prompt), models.image)


# === Videogenerierung ===
@tool(response_format="content_and_artifact")
def generate_video(prompt: str, runtime: ToolRuntime[Any], start_image: Optional[str] = None) -> tuple[str, dict]:
    """Erzeugt ein kurzes Video mit Ton und zeigt es dem Nutzer im Chat an. Nutze dieses Tool, wenn der
    Nutzer ein Video, einen Clip oder eine Animation möchte. Dauert mehrere Minuten.

    Args:
        prompt: Beschreibung des gewünschten Videos.
        start_image: Optional: Pfad eines Bildes im Workspace, aus dem das Video entstehen soll, z. B. "Uploads/foto.png".
    """
    models = getattr(runtime.context, "models", None)
    prompt = video_agent.write_prompt(prompt, model_name=models.image_prompt if models else None)
    return video_agent.generate(prompt, models.video if models else None, start_image)


TOOLS = [search_documents, list_files, read_file, write_file, make_directory, search_files, generate_image, generate_video]
