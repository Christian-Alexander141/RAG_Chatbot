"""Antwortqualität messen und Writer-Modelle vergleichen.

Aufruf: python main.py --mode eval [--args '{"datei": "eval/fragen.json", "writer": ["modellA", "modellB"]}']

Läuft einen Fragenkatalog (JSON: [{"frage": "…", "erwarten": ["stichwort", …]}, …]) durch den Chat und
zählt, wie viele erwartete Stichworte in der Antwort stehen. Ohne "writer" läuft der eingestellte
Writer; mit "writer"-Liste beantwortet jedes genannte Modell dieselben Fragen — so sieht man in
Minuten, welches kleine Modell die besseren Antworten schreibt. Der Werkzeug-Agent bleibt, wie
konfiguriert; jeder Frage bekommt ihren eigenen Chat, damit sich Fragen nicht gegenseitig beeinflussen.

Der Katalog gehört ans Unternehmen: eval/fragen.json mit echten Fragen und erwarteten Stichworten
füllen (eine Rückfrage braucht eine eigene Zeile mit eindeutigem Stichwort).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from rag_chatpipline import config

from . import chat_agent, feedback
from .models import ModelChoice

logger = logging.getLogger(__name__)

STANDARD_FRAGEN = Path("eval/fragen.json")


def lade_fragen(datei: Optional[str]) -> list[dict]:
    """Liest den Fragenkatalog. Ohne Angabe: eval/fragen.json, fehlt die Datei: ein Mini-Katalog."""
    pfad = Path(datei) if datei else config.ROOT / STANDARD_FRAGEN
    if not pfad.is_file():
        raise SystemExit(f"Fragenkatalog fehlt: {pfad}. Anlegen als JSON-Liste mit 'frage' und 'erwarten', "
                         'z. B. [{"frage": "Was gilt für Frühstück?", "erwarten": ["frühstück", "euro"]}]')
    try:
        fragen = json.loads(pfad.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{pfad} ist kein gültiges JSON: {exc}") from exc
    if not isinstance(fragen, list) or not fragen or not all(isinstance(f, dict) for f in fragen):
        raise SystemExit(f"{pfad} muss eine JSON-Liste mit Einträgen {{'frage': …, 'erwarten': […]}} sein.")
    return fragen


def stichwort_anteil(antwort: str, erwarten: list[str]) -> tuple[float, list[str], list[str]]:
    """Wie viele erwarteten Stichworte stehen in der Antwort? Groß-/Kleinschreibung egal.

    Gibt (Anteil 0 bis 1, gefundene, fehlende) zurück.
    """
    text = (antwort or "").casefold()
    gefunden = [wort for wort in erwarten if wort.casefold() in text]
    fehlend = [wort for wort in erwarten if wort.casefold() not in text]
    anteil = (len(gefunden) / len(erwarten)) if erwarten else 1.0
    return anteil, gefunden, fehlend


def statistik() -> None:
    """Nutzerfeedback und Wissenslücken ausgeben (gesammelt in memory/, siehe Agents/feedback.py).

    Das echte Nutzerfeedback zeigt, wo der Chatbot schwach ist; die Wissenslücken zeigen, welche
    Fragen ohne Treffer in den Firmendokumenten blieben und darum aus dem Modellwissen beantwortet
    wurden — meist fehlt dort ein Dokument.
    """
    eintraege = feedback.lade_feedback()
    print(f"\n=== Nutzerfeedback (memory/{feedback.FEEDBACK_DATEI}) ===")
    if not eintraege:
        print("  Noch keins. Die Knöpfe unter den Antworten füllen diese Liste.")
    else:
        schlecht = [e for e in eintraege if str(e.get("bewertung")) == "schlecht"]
        print(f"  {len(eintraege) - len(schlecht)} gute, {len(schlecht)} kritische Bewertungen")
        for eintrag in schlecht[-20:]:  # die jüngsten kritischen: Frage und Begründung
            print(f"  [{eintrag.get('zeit', '?')}] {eintrag.get('frage', '')}")
            print(f"      Grund: {eintrag.get('grund', '')}")
    luecken = feedback.lade_luecken()
    print(f"\n=== Wissenslücken (memory/{feedback.LUCKEN_DATEI}) ===")
    if not luecken:
        print("  Noch keine protokollierten Fragen ohne Treffer.")
        return
    print("  Diese Fragen beantwortete der Chatbot aus dem Modellwissen. Was fehlt in der Wissensbasis?")
    haeufigkeit: dict[str, int] = {}
    for eintrag in luecken:
        frage = str(eintrag.get("frage", "")).strip()
        if frage:
            haeufigkeit[frage] = haeufigkeit.get(frage, 0) + 1
    for frage, anzahl in sorted(haeufigkeit.items(), key=lambda item: (-item[1], item[0]))[:20]:
        print(f"  {anzahl}x  {frage}")


def cli(arguments: str = "{}") -> int:
    """Führt den Vergleich aus. arguments: JSON mit "datei" (Fragenkatalog), "writer" (Modellnamen)
    und "statistik" (wahr: nur Nutzerfeedback und Wissenslücken ausgeben, ohne Fragen zu stellen)."""
    try:
        arg = json.loads(arguments or "{}")
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Ungültige Argumente {arguments!r}: {exc}") from exc
    if arg.get("statistik"):
        statistik()
        return 0
    fragen = lade_fragen(arg.get("datei"))
    writer_namen: list[Optional[str]] = arg.get("writer") or [None]  # None = eingestellter Writer
    if not isinstance(writer_namen, list) or not writer_namen:
        raise SystemExit('"writer" muss eine Liste von Modellnamen sein.')

    auswahl = ModelChoice.defaults()
    agent = chat_agent.get_agent(auswahl.agent)
    # Die Fragen hier sind Testfragen, keine echten Nutzerfragen: Sie dürfen die Liste der
    # Wissenslücken nicht füllen.
    feedback.protokolliere_luecken = False
    ergebnisse = []
    for name in writer_namen:
        writer_modell = chat_agent.build_chat_model(name, auswahl.agent) if name else None
        label = name or f"{auswahl.chat} (eingestellt)"
        print(f"\n=== Writer-Modell: {label} — Agent: {auswahl.agent} ===")
        anteile, dauern = [], []
        for nummer, eintrag in enumerate(fragen, start=1):
            frage = str(eintrag.get("frage", "")).strip()
            erwarten = [str(w) for w in eintrag.get("erwarten", []) if str(w).strip()]
            start = time.monotonic()
            ergebnis = chat_agent.chat(frage, chat_id=f"eval-{nummer}", agent=agent, chat_model=writer_modell)
            dauer = time.monotonic() - start
            anteil, gefunden, fehlend = stichwort_anteil(ergebnis["text"], erwarten)
            anteile.append(anteil)
            dauern.append(dauer)
            print(f"\n[{nummer}] {frage}")
            print(f"    Antwort: {ergebnis['text']}")
            print(f"    Stichworte: {len(gefunden)}/{len(erwarten)}"
                  + (f" — fehlt: {', '.join(fehlend)}" if fehlend else "")
                  + f" — {dauer:.1f} s")
        gesamt = sum(anteile) / len(anteile)
        mittel = sum(dauern) / len(dauern)
        ergebnisse.append((label, gesamt, mittel))
        print(f"\n-- {label}: Stichworte {gesamt:.0%}, im Schnitt {mittel:.1f} s je Frage")

    print("\n=== Vergleich ===")
    for label, gesamt, mittel in sorted(ergebnisse, key=lambda e: -e[1]):
        print(f"  {gesamt:5.0%}  {mittel:4.1f} s/ Frage  {label}")
    statistik()  # und noch das Feedback der echten Nutzer samt Wissenslücken
    return 0
