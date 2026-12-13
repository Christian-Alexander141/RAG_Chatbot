"""Beispielfragen für den Start eines neuen Chats (klickbare Chips unter der Begrüßung).

Die Chips zeigen, was der Chatbot kann — und richten sich nach dem, was eingerichtet ist: gibt es
Dokumente in der Wissensbasis, wird eines davon als Beispiel für die Dokumentsuche angeboten; jedes
aktive Plugin darf Beispiele mitbringen (Plugin.beispiele); ist ein Bildmodell heruntergeladen,
wird ein Bildwunsch vorgeschlagen.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

MAX_BEISPIELE = 5
MAX_DOKUMENT_NAME = 40  # längere Dateinamen geben unleserliche Chips


def build(groups: Optional[Sequence[str]] = None) -> list[str]:
    """3 bis 5 Beispielfragen für die Chips am Chatstart. groups: AD-Gruppen des Nutzers."""
    from Agents import models, plugins
    from rag_chatpipline import knowledge_base

    fragen: list[str] = []
    try:
        namen = list(knowledge_base.list_sources())
    except Exception:  # Wissensbasis nicht erreichbar: ohne Dokument-Beispiel weitermachen
        logger.warning("Wissensbasis für die Beispielfragen nicht erreichbar", exc_info=True)
        namen = []
    if namen:  # Dokumentsuche ohne Modell: ein echtes Dokument aus der Wissensbasis anbieten
        kuerzester = min(namen, key=lambda name: len(Path(name).stem))
        stamm = Path(kuerzester).stem
        if len(stamm) <= MAX_DOKUMENT_NAME:
            fragen.append(f"Gib mir {stamm}")
    for plugin in plugins.allowed(groups):  # höchstens ein Beispiel je Plugin
        if not plugin.beispiele or len(fragen) >= MAX_BEISPIELE - 1:
            continue  # der Bildwunsch braucht noch Platz
        beispiel = plugin.beispiele[0]
        if beispiel not in fragen:
            fragen.append(beispiel)
    if models.image_models() and len(fragen) < MAX_BEISPIELE:
        fragen.append("Erstelle ein Bild von einem Zahnrad in einem CAD-Programm")
    if not fragen:
        return ["Was kannst du für mich tun?"]  # nichts eingerichtet: die Frage passt immer
    return fragen[:MAX_BEISPIELE]
