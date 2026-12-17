"""Automatische Modellwahl (Router): stuft jede Frage ein und wählt das passende Modell.

- einstufen() bewertet eine Nachricht deterministisch ohne Modell in Punkte und eine Stufe
  (einfach / komplex / sehr_komplex), siehe Punktetabelle in einstufen().
- waehlen() mappt die Stufe auf ein installiertes Modell: einfach -> kleines lokales Modell,
  komplex -> großes lokales Modell (ersatzweise Cloud, falls erlaubt), sehr_komplex -> Cloud-Modell
  (ersatzweise großes lokales Modell). Fehlt eine Stufe, fällt der Router zurück und begründet das
  in "hinweis". Ohne erreichbares Ollama gelten die Modelle aus den Einstellungen (basis).

Die Schwellen und festen Modellvorgaben kommen aus der Konfiguration und werden bei jedem Aufruf
neu gelesen, damit Tests sie per monkeypatch ändern können.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rag_chatpipline import config, ollama_models

from .models import ModelChoice

# Anhang-Hinweis der Oberfläche wird vor dem Zählen abgetrennt (siehe chainlit_app.py).
ANHANG_HINWEIS = "[Angehängte Dateien im Workspace:"

_BEGRUESSUNG_EINZEL = {"hallo", "hi", "hey", "moin", "danke", "tschüss", "tschuess", "ok", "okay", "super"}
_BEGRUESSUNG_MEHRWORT = ("guten morgen", "guten tag", "guten abend", "vielen dank", "alles klar")

_ANALYSE = re.compile(
    r"analys|vergleich|bewert|begr[üu]nd|beurteil|abw[äa]g|vor- und nachteil|vorteile und nachteile|"
    r"strategie|konzept|entwirf|entwerf|optimier|schritt f[üu]r schritt|ausf[üu]hrlich|detailliert|erl[äa]uter",
    re.IGNORECASE,
)
_CODE = re.compile(
    r"\bcode\b|quellcode|programmier|\bskript|\bscript|python|javascript|\bsql\b|regex|```|"
    r"berechne|rechne aus|formel|gleichung|statistik|regression",
    re.IGNORECASE,
)
_TEXT_TAT = re.compile(r"schreib|verfass|formulier|erstell", re.IGNORECASE)
_TEXT_ZIEL = re.compile(
    r"bericht|artikel|brief|e-?mail|mail|text|zusammenfassung|pr[äa]sentation|angebot|protokoll",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Einstufung:
    stufe: str                 # "einfach" | "komplex" | "sehr_komplex"
    punkte: int
    gruende: tuple[str, ...]   # z. B. ("Analyse", "lang")


@dataclass(frozen=True)
class Routing:
    stufe: str                 # aus der Einstufung
    ziel: str                  # tatsächlich genutzt: "klein" | "gross" | "cloud" | "einstellungen"
    agent: str                 # Modell für den Werkzeug-Agenten (braucht Tool-Calling)
    chat: str                  # Modell für die Schlussantwort; gleich agent = kein zweiter Schritt
    gruende: tuple[str, ...]
    hinweis: str = ""          # Rückfall in verständlichem Deutsch, sonst leer


def _ist_begruessung(text: str) -> bool:
    """Kurze Floskel am Satzanfang (hallo, danke, guten Tag, ...): höchstens 6 Wörter."""
    if len(text.split()) > 6:
        return False
    klein = text.lower()
    erstes = re.match(r"[a-zäöüß]+", klein)
    if erstes and erstes.group(0) in _BEGRUESSUNG_EINZEL:
        return True
    return any(klein.startswith(f) for f in _BEGRUESSUNG_MEHRWORT)


def einstufen(nachricht: str) -> Einstufung:
    """Bewertet die Nachricht in Punkten und stuft sie ein. Läuft ohne Modell, deterministisch."""
    hat_anhang = ANHANG_HINWEIS in nachricht
    text = nachricht.split(ANHANG_HINWEIS)[0] if hat_anhang else nachricht
    if _ist_begruessung(text.strip()):
        return Einstufung("einfach", 0, ("Begrüßung",))

    klein = text.lower()
    woerter = text.split()
    punkte = 0
    gruende: list[str] = []
    if _ANALYSE.search(klein):
        punkte += 2
        gruende.append("Analyse")
    if _CODE.search(klein):
        punkte += 2
        gruende.append("Code/Rechnen")
    if _TEXT_TAT.search(klein) and _TEXT_ZIEL.search(klein):
        punkte += 1
        gruende.append("Text erstellen")
    if len(woerter) > 25:
        punkte += 1
        gruende.append("lang")
    if len(woerter) > 80:
        punkte += 1
        gruende.append("sehr lang")
    if len(text) > 1500:
        punkte += 1
        gruende.append("langer Text")
    if text.count("?") >= 2:
        punkte += 1
        gruende.append("mehrere Fragen")
    if hat_anhang:
        punkte += 1
        gruende.append("Anhang")

    sehr = config.ROUTER_VERY_COMPLEX_SCORE
    komplex = config.ROUTER_COMPLEX_SCORE
    if punkte >= sehr:
        stufe = "sehr_komplex"
    elif punkte >= komplex:
        stufe = "komplex"
    else:
        stufe = "einfach"
    return Einstufung(stufe, punkte, tuple(gruende))


def _kleinstes(lokal: dict[str, list[str]], sizes: dict[str, float], mit_tools: bool) -> str | None:
    """Kleinstes lokales Modell (bei gleicher Größe alphabetisch), Modelle ohne Größenangabe gelten als
    unendlich groß. mit_tools=True schränkt auf Modelle mit Tool-Calling ein."""
    pool = [n for n in lokal if (not mit_tools or "tools" in lokal[n])]
    if not pool:
        return None
    return min(pool, key=lambda n: (sizes.get(n, float("inf")), n))


def _waehle_klein(lokal: dict[str, list[str]], sizes: dict[str, float]) -> str:
    vorgabe = config.ROUTER_SMALL_MODEL
    if vorgabe and vorgabe in lokal:
        return vorgabe
    return _kleinstes(lokal, sizes, mit_tools=True) or _kleinstes(lokal, sizes, mit_tools=False)


def _waehle_gross(lokal: dict[str, list[str]], sizes: dict[str, float]) -> str | None:
    """Größtes lokales Modell über ROUTER_SMALL_MAX_B Milliarden Parameter; Modelle mit tools haben
    Vorrang, Modelle ohne Größenangabe zählen nicht als groß."""
    vorgabe = config.ROUTER_LARGE_MODEL
    if vorgabe and vorgabe in lokal:
        return vorgabe
    kandidaten = [n for n in lokal if n in sizes and sizes[n] > config.ROUTER_SMALL_MAX_B]
    if not kandidaten:
        return None
    return sorted(kandidaten, key=lambda n: (not ("tools" in lokal[n]), -sizes[n], n))[0]


def _waehle_cloud(cloud: dict[str, list[str]], sizes: dict[str, float]) -> str | None:
    """ROUTER_CLOUD_MODEL, sonst das größte Cloud-Modell mit tools, ersatzweise das größte überhaupt."""
    vorgabe = config.ROUTER_CLOUD_MODEL
    if vorgabe and vorgabe in cloud:
        return vorgabe
    with_tools = [n for n in cloud if "tools" in cloud[n]]
    pool = with_tools or list(cloud)
    if not pool:
        return None
    return sorted(pool, key=lambda n: (-sizes.get(n, 0.0), n))[0]


def waehlen(nachricht: str, basis: ModelChoice, cloud_erlaubt: bool) -> Routing:
    """Wählt das Modell zur Nachricht: einstufen, dann Stufe auf klein/gross/cloud mit Rückfall abbilden.
    basis liefert nur den Rückfall, wenn kein lokales Modell verfügbar ist (Bild-/Videomodelle sind
    nicht Sache des Routers)."""
    e = einstufen(nachricht)
    alle_lokal = ollama_models.local_models()
    if not alle_lokal:
        return Routing(e.stufe, "einstellungen", basis.agent, basis.chat, e.gruende,
                       "Ollama nicht erreichbar, es gelten die Modelle aus den Einstellungen.")
    lokal = {n: caps for n, caps in alle_lokal.items() if "completion" in caps}
    if not lokal:
        return Routing(e.stufe, "einstellungen", basis.agent, basis.chat, e.gruende,
                       "Kein lokales Sprachmodell installiert, es gelten die Modelle aus den Einstellungen.")
    sizes = ollama_models.parameter_sizes()
    cloud = {n: caps for n, caps in ollama_models.cloud_models().items() if "completion" in caps} if cloud_erlaubt else {}

    klein = _waehle_klein(lokal, sizes)
    modelle = {"klein": klein, "gross": _waehle_gross(lokal, sizes),
               "cloud": _waehle_cloud(cloud, sizes) if cloud_erlaubt else None}
    kette = {"einfach": ["klein"],
             "komplex": ["gross", "cloud", "klein"],
             "sehr_komplex": ["cloud", "gross", "klein"]}[e.stufe]
    # Cloud ohne Erlaubnis fällt aus der Kette, ohne dass es als Rückfall zählt.
    moeglich = [z for z in kette if z != "cloud" or cloud_erlaubt]
    ziel = next(z for z in moeglich if modelle[z])

    # Hinweis aus den tatsächlich übersprungenen Stufen; Cloud ohne Erlaubnis ist nicht in
    # "moeglich" und zählt daher nicht als übersprungen.
    hinweis = ""
    uebersprungen = set(moeglich[:moeglich.index(ziel)])
    if uebersprungen == {"cloud"}:
        hinweis = "Kein Cloud-Modell verfügbar, das große lokale Modell antwortet."
    elif uebersprungen == {"gross"} and ziel == "cloud":
        hinweis = "Kein großes lokales Modell installiert, das Cloud-Modell antwortet."
    elif uebersprungen == {"gross"}:
        hinweis = "Kein großes lokales Modell installiert, das kleine Modell antwortet."
    elif uebersprungen == {"cloud", "gross"}:
        hinweis = "Weder Cloud- noch großes lokales Modell verfügbar, das kleine Modell antwortet."

    gewaehlt = modelle[ziel]
    faehigkeiten = lokal.get(gewaehlt) or cloud.get(gewaehlt) or []
    if "tools" in faehigkeiten:
        agent = chat = gewaehlt  # ein Modell für beides: kein zweiter Schreibschritt
    else:
        agent, chat = klein, gewaehlt
    return Routing(e.stufe, ziel, agent, chat, e.gruende, hinweis)
