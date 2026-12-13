"""Nutzerfeedback und Wissenslücken sammeln, je eine JSON-Zeilen-Datei unter memory/.

- feedback.jsonl: Bewertung einer Antwort über die Knöpfe unter der Antwort ("gut" oder "schlecht",
  bei "schlecht" mit Begründung).
- wissensluecken.jsonl: jede erste Frage, auf die die Wissensbasis nichts Passendes lieferte und die
  darum aus dem Modellwissen beantwortet wurde. Wer die Liste durchgeht, sieht, welche Dokumente
  fehlen — der häufigste Grund für schlechte Antworten eines Firmenchatbots.

Ohne Nutzernamen: Es steht nur die Frage (und bei Feedback die Antwort) in den Dateien. Die Auswertung
zeigt der Evaluations-Modus (python main.py --mode eval, siehe evaluate.py). Der schaltet das
Protokollieren der Lücken aus, damit seine Testfragen die Liste nicht füllen.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

from rag_chatpipline import config

logger = logging.getLogger(__name__)

FEEDBACK_DATEI = "feedback.jsonl"
LUCKEN_DATEI = "wissensluecken.jsonl"
# False, solange der Evaluations-Modus Fragen durch den Chat schickt: keine Lücken protokollieren.
protokolliere_luecken = True


def _anhaengen(datei_name: str, eintrag: dict) -> None:
    """Hängt eine JSON-Zeile an memory/<datei_name> an. Darf den Chat nie stören."""
    try:
        config.MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        zeile = json.dumps({"zeit": datetime.now().isoformat(timespec="seconds"), **eintrag},
                           ensure_ascii=False)
        with (config.MEMORY_DIR / datei_name).open("a", encoding="utf-8") as f:
            f.write(zeile + "\n")
    except Exception:
        logger.warning("Konnte %s nicht schreiben", datei_name, exc_info=True)


def log_feedback(bewertung: str, frage: str, antwort: str, grund: str = "", chat: str = "") -> None:
    """Speichert die Bewertung einer Antwort (Knöpfe unter der Antwort in der Oberfläche)."""
    _anhaengen(FEEDBACK_DATEI, {"bewertung": bewertung, "frage": frage, "antwort": antwort,
                                "grund": grund, "chat": chat})


def log_luecke(frage: str) -> None:
    """Speichert eine Frage, die ohne Treffer in den Firmendokumenten blieb."""
    if not protokolliere_luecken:
        return
    _anhaengen(LUCKEN_DATEI, {"frage": frage})


def _lesen(datei_name: str) -> list[dict]:
    """Liest die JSON-Zeilen einer Datei. Ungültige Zeilen (z. B. abgebrochenes Schreiben) überspringt sie."""
    pfad = config.MEMORY_DIR / datei_name
    if not pfad.is_file():
        return []
    eintraege: list[dict] = []
    try:
        for zeile in pfad.read_text(encoding="utf-8").splitlines():
            try:
                eintrag = json.loads(zeile)
            except json.JSONDecodeError:
                logger.warning("Überspringe ungültige Zeile in %s", datei_name)
                continue
            if isinstance(eintrag, dict):
                eintraege.append(eintrag)
    except Exception:
        logger.warning("Konnte %s nicht lesen", datei_name, exc_info=True)
    return eintraege


def lade_feedback() -> list[dict]:
    """Alle gespeicherten Bewertungen, älteste zuerst."""
    return _lesen(FEEDBACK_DATEI)


def lade_luecken() -> list[dict]:
    """Alle protokollierten Wissenslücken, älteste zuerst."""
    return _lesen(LUCKEN_DATEI)
