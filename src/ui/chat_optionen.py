"""Hilfsfunktionen für die Schalter der Chat-Oberfläche: Firmenwissen an/aus (Mode im Eingabefeld)
und lesbarer Text für den Arbeitsschritt „Modellwahl“.

Dieses Modul importiert bewusst nicht chainlit, damit es sich ohne Oberfläche testen lässt
(ein chainlit-Import legt im Arbeitsordner einen Ordner .chainlit/ an).
"""
from __future__ import annotations

FIRMENWISSEN = "firmenwissen"  # Mode-ID des Firmenwissen-Auswahlfelds im Eingabefeld
AN = "an"    # Options-ID: Firmenwissen an
AUS = "aus"  # Options-ID: Firmenwissen aus


def rag_aus_modes(modes: dict | None, bisher: bool) -> bool:
    """Firmenwissen-Wert aus den Modes der Nachricht: {"firmenwissen": "an"} -> True, "aus" -> False.
    Fehlt der Eintrag, hat er einen unbekannten Wert oder ist modes None, bleibt bisher."""
    if not modes:
        return bisher
    wert = modes.get(FIRMENWISSEN)
    if wert == AN:
        return True
    if wert == AUS:
        return False
    return bisher


_STUFE_TEXTE = {
    "einfach": "Einfache Frage",
    "komplex": "Komplexe Frage",
    "sehr_komplex": "Sehr komplexe Frage",
}
_ZIEL_TEXTE = {
    "klein": "kleines lokales Modell",
    "gross": "großes lokales Modell",
    "cloud": "Cloud-Modell (fremder Server)",
    "einstellungen": "Modelle aus den Einstellungen",
}


def routing_text(ereignis: dict) -> str:
    """Lesbarer Text für den Arbeitsschritt „Modellwahl“ aus dem routing-Ereignis von chat_stream."""
    stufe = _STUFE_TEXTE.get(ereignis.get("stufe", ""), ereignis.get("stufe", ""))
    gruende = ereignis.get("gruende") or []
    kopf = stufe + (f" ({', '.join(gruende)})" if gruende else "")
    ziel = _ZIEL_TEXTE.get(ereignis.get("ziel", ""), ereignis.get("ziel", ""))
    chat = ereignis.get("chat", "")
    zeilen = [f"{kopf} → {ziel} `{chat}`"]
    agent = ereignis.get("agent", "")
    if agent and chat and agent != chat:
        zeilen.append(f"Werkzeuge: `{agent}`, Antwort: `{chat}`")
    hinweis = ereignis.get("hinweis") or ""
    if hinweis:
        zeilen.append(hinweis)
    return "\n".join(zeilen)
