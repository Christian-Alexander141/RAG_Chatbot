import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from Agents import model_router
from Agents.models import ModelChoice
from rag_chatpipline import config, ollama_models

BASIS = ModelChoice("basis-chat", "basis-agent", "basis-prompt", "basis-bild")

SEHR_KOMPLEX = ("Schreibe ein Python-Skript, das die Umsätze aus der CSV einliest, und erkläre Schritt für "
                "Schritt, wie es funktioniert. Welche Fehler können auftreten? Wie teste ich es?")
KOMPLEX = "Vergleiche die Reisekostenrichtlinie mit der Homeoffice-Regelung und begründe, welche strenger ist."

NUR_KLEIN = {"klein:2b": ["completion", "tools"], "klein:3b": ["completion", "tools"]}
CLOUD = {"cloud:120b": ["completion", "tools"]}
SIZES = {"klein:2b": 2.0, "klein:3b": 3.0, "cloud:120b": 120.0}
GROSS = {"gross:30b": ["completion", "tools"], **NUR_KLEIN}
GROSS_SIZES = {**SIZES, "gross:30b": 30.0}


@pytest.fixture(autouse=True)
def router_vorgaben_zuruecksetzen(monkeypatch):
    """Jeder Test startet mit den Standard-Schwellen und leeren Modellvorgaben."""
    monkeypatch.setattr(config, "ROUTER_SMALL_MODEL", "")
    monkeypatch.setattr(config, "ROUTER_LARGE_MODEL", "")
    monkeypatch.setattr(config, "ROUTER_CLOUD_MODEL", "")
    monkeypatch.setattr(config, "ROUTER_SMALL_MAX_B", 4.0)
    monkeypatch.setattr(config, "ROUTER_COMPLEX_SCORE", 2)
    monkeypatch.setattr(config, "ROUTER_VERY_COMPLEX_SCORE", 4)


def _fake_ollama(monkeypatch, tags, caps, zaehler=None):
    def fake(path, payload=None):
        if zaehler is not None:
            zaehler.append(path)
        if path == "/api/tags":
            return tags
        return {"capabilities": caps[payload["model"]]}

    monkeypatch.setattr(ollama_models, "_ollama", fake)
    return zaehler


def _modelle(monkeypatch, lokal, cloud, sizes):
    monkeypatch.setattr(ollama_models, "local_models", lambda: lokal)
    monkeypatch.setattr(ollama_models, "cloud_models", lambda: cloud)
    monkeypatch.setattr(ollama_models, "parameter_sizes", lambda: sizes)


# --- parameter_sizes ---

def test_parameter_sizes_rechnet_b_m_und_t_um_und_laesst_kaputte_weg(monkeypatch):
    tags = {"models": [
        {"name": "a:1", "details": {"parameter_size": "2.3B"}},
        {"name": "b:2", "details": {"parameter_size": "277.45M"}},
        {"name": "c:3", "details": {"parameter_size": "116.8B"}},
        {"name": "d:4", "details": {"parameter_size": "1.2T"}},
        {"name": "kaputt:5", "details": {"parameter_size": "viele"}},
        {"name": "ohne:6"},  # kein details
        {"name": "cloud:7", "details": {"parameter_size": "120B"}, "remote_host": "https://ollama.com:443"},
    ]}
    _fake_ollama(monkeypatch, tags, {})
    assert ollama_models.parameter_sizes() == {
        "a:1": 2.3, "b:2": 0.27745, "c:3": 116.8, "d:4": 1200.0, "cloud:7": 120.0,
    }


def test_parameter_sizes_ohne_ollama_ist_leer(monkeypatch):
    def offline(*args, **kwargs):
        raise ConnectionError("aus")

    monkeypatch.setattr(ollama_models, "_ollama", offline)
    assert ollama_models.parameter_sizes() == {}


# --- Cache ---

def test_cache_fragt_beim_zweiten_aufruf_nicht_erneut(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_CACHE_SECONDS", 60)
    zaehler = _fake_ollama(monkeypatch, {"models": [{"name": "m:1b"}]}, {"m:1b": ["completion", "tools"]}, [])
    ollama_models.local_models()
    ollama_models.local_models()
    ollama_models.parameter_sizes()
    assert zaehler.count("/api/tags") == 1
    assert zaehler.count("/api/show") == 1


def test_cache_aus_bei_ollama_cache_seconds_0(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_CACHE_SECONDS", 0)
    zaehler = _fake_ollama(monkeypatch, {"models": [{"name": "m:1b"}]}, {"m:1b": ["completion"]}, [])
    ollama_models.local_models()
    ollama_models.local_models()
    assert zaehler.count("/api/tags") == 2


def test_fehlschlaege_werden_nicht_gecacht(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_CACHE_SECONDS", 60)
    state = {"aus": True}
    zaehler = []

    def fake(path, payload=None):
        zaehler.append(path)
        if state["aus"]:
            raise ConnectionError("aus")
        return {"models": [{"name": "m:1b"}]}

    monkeypatch.setattr(ollama_models, "_ollama", fake)
    assert ollama_models.local_models() == {}
    state["aus"] = False
    assert ollama_models.local_models() == {"m:1b": ["completion"]}
    assert zaehler.count("/api/tags") == 2  # der Fehlschlag wurde nicht zwischengespeichert


def test_einzelner_modellfehlschlag_wird_nicht_gecacht(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_CACHE_SECONDS", 60)
    tags = {"models": [{"name": "ok:1b"}, {"name": "kaputt:2b"}]}
    show_aufrufe = []

    def fake(path, payload=None):
        if path == "/api/tags":
            return tags
        show_aufrufe.append(payload["model"])
        if payload["model"] == "kaputt:2b":
            raise OSError("HTTP 410")
        return {"capabilities": ["completion"]}

    monkeypatch.setattr(ollama_models, "_ollama", fake)
    assert ollama_models.local_models() == {"ok:1b": ["completion"]}
    ollama_models.local_models()
    assert show_aufrufe.count("ok:1b") == 1  # Erfolg wurde gecacht
    assert show_aufrufe.count("kaputt:2b") == 2  # Fehlschlag nicht: wird erneut versucht


# --- einstufen ---

@pytest.mark.parametrize("nachricht,stufe", [
    ("Hallo!", "einfach"),
    ("Danke, super!", "einfach"),
    ("Was kostet das Frühstück auf Dienstreisen?", "einfach"),
    ("Warum ist der Himmel blau?", "einfach"),
    ("Schreib mir eine kurze E-Mail an Herrn Meier, dass ich morgen später komme.", "einfach"),
    ("Vergleiche die Reisekostenrichtlinie mit der Homeoffice-Regelung und begründe, welche strenger ist.", "komplex"),
    ("Berechne die Abschreibung für einen Laptop über drei Jahre.", "komplex"),
    (SEHR_KOMPLEX, "sehr_komplex"),
])
def test_einstufen_stufen(nachricht, stufe):
    assert model_router.einstufen(nachricht).stufe == stufe


def test_begruessung_ist_sofort_einfach_mit_grund(monkeypatch):
    for nachricht in ("Guten Morgen!", "vielen dank", "Alles klar", "ok"):
        e = model_router.einstufen(nachricht)
        assert e.stufe == "einfach" and e.punkte == 0 and e.gruende == ("Begrüßung",)


def test_anhang_gibt_einen_punkt_gegenueberderselben_frage_ohne():
    ohne = model_router.einstufen(KOMPLEX)
    mit = model_router.einstufen(KOMPLEX + "\n\n[Angehängte Dateien im Workspace: `Uploads/a.csv`]")
    assert mit.punkte == ohne.punkte + 1 and "Anhang" in mit.gruende


def test_schwellen_werden_bei_jedem_aufruf_aus_config_gelesen(monkeypatch):
    assert model_router.einstufen("Vergleiche A mit B.").stufe == "komplex"  # 2 Punkte
    monkeypatch.setattr(config, "ROUTER_COMPLEX_SCORE", 3)
    assert model_router.einstufen("Vergleiche A mit B.").stufe == "einfach"
    monkeypatch.setattr(config, "ROUTER_VERY_COMPLEX_SCORE", 2)
    assert model_router.einstufen("Vergleiche A mit B.").stufe == "sehr_komplex"


def test_gross_und_kleinschreibung_ist_egal():
    assert model_router.einstufen("VERGLEICHE A MIT B.").stufe == "komplex"
    assert model_router.einstufen("HALLO!").stufe == "einfach"


@pytest.mark.parametrize("nachricht", [
    "Gibt es bei uns einen Dresscode?",
    "Welche Förderprogramme gibt es für Weiterbildung?",
    "Wo liegt das Manuskript für die Präsentation?",
])
def test_code_rechnen_trifft_nicht_bei_ungefaehrlichen_woertern(nachricht):
    e = model_router.einstufen(nachricht)
    assert e.stufe == "einfach" and "Code/Rechnen" not in e.gruende


@pytest.mark.parametrize("nachricht", [
    "Programmiere eine Funktion, die Rechnungen prüft.",
    "Wie sieht der Quellcode dafür aus?",
])
def test_code_rechnen_trifft_bei_echten_code_woertern(nachricht):
    e = model_router.einstufen(nachricht)
    assert e.stufe == "komplex" and "Code/Rechnen" in e.gruende


# --- waehlen ---

def test_einfach_geht_an_kleinstes_lokales_mit_tools(monkeypatch):
    _modelle(monkeypatch, NUR_KLEIN, CLOUD, SIZES)
    r = model_router.waehlen("Hallo!", BASIS, cloud_erlaubt=True)
    assert r.ziel == "klein" and r.agent == r.chat == "klein:2b" and r.hinweis == ""


def test_gleiche_groesse_entscheidet_der_name_alphabetisch(monkeypatch):
    lokal = {"zeta:2b": ["completion", "tools"], "alpha:2b": ["completion", "tools"]}
    _modelle(monkeypatch, lokal, {}, {"zeta:2b": 2.0, "alpha:2b": 2.0})
    assert model_router.waehlen("Hallo!", BASIS, cloud_erlaubt=False).chat == "alpha:2b"


def test_kein_modell_mit_tools_nimmt_kleinstes_lokales_ueberhaupt(monkeypatch):
    lokal = {"a:3b": ["completion"], "b:2b": ["completion"]}
    _modelle(monkeypatch, lokal, {}, {"a:3b": 3.0, "b:2b": 2.0})
    r = model_router.waehlen("Hallo!", BASIS, cloud_erlaubt=False)
    assert r.ziel == "klein" and r.chat == "b:2b" and r.agent == "b:2b"


def test_komplex_an_grosses_lokalales_ohne_hinweis(monkeypatch):
    _modelle(monkeypatch, GROSS, CLOUD, GROSS_SIZES)
    r = model_router.waehlen(KOMPLEX, BASIS, cloud_erlaubt=False)
    assert r.ziel == "gross" and r.agent == r.chat == "gross:30b" and r.hinweis == ""


def test_komplex_ohne_grosses_lokal_an_cloud_wenn_erlaubt_mit_hinweis(monkeypatch):
    _modelle(monkeypatch, NUR_KLEIN, CLOUD, SIZES)
    r = model_router.waehlen(KOMPLEX, BASIS, cloud_erlaubt=True)
    assert r.ziel == "cloud" and r.chat == "cloud:120b"
    assert r.hinweis == "Kein großes lokales Modell installiert, das Cloud-Modell antwortet."


def test_komplex_ohne_grosses_lokal_und_ohne_cloud_an_klein_mit_hinweis(monkeypatch):
    _modelle(monkeypatch, NUR_KLEIN, {}, SIZES)
    r = model_router.waehlen(KOMPLEX, BASIS, cloud_erlaubt=True)
    assert r.ziel == "klein" and r.chat == "klein:2b"
    assert r.hinweis == "Weder Cloud- noch großes lokales Modell verfügbar, das kleine Modell antwortet."


def test_sehr_komplex_an_cloud_wenn_erlaubt_sonst_gross_ohne_hinweis(monkeypatch):
    _modelle(monkeypatch, GROSS, CLOUD, GROSS_SIZES)
    r = model_router.waehlen(SEHR_KOMPLEX, BASIS, cloud_erlaubt=True)
    assert r.stufe == "sehr_komplex" and r.ziel == "cloud" and r.chat == "cloud:120b"
    r2 = model_router.waehlen(SEHR_KOMPLEX, BASIS, cloud_erlaubt=False)
    assert r2.ziel == "gross" and r2.chat == "gross:30b" and r2.hinweis == ""  # Cloud nur mangels Erlaubnis übersprungen


def test_sehr_komplex_ohne_cloud_und_ohne_gross_an_klein_mit_hinweis(monkeypatch):
    _modelle(monkeypatch, NUR_KLEIN, {}, SIZES)
    r = model_router.waehlen(SEHR_KOMPLEX, BASIS, cloud_erlaubt=True)
    assert r.ziel == "klein"
    assert r.hinweis == "Weder Cloud- noch großes lokales Modell verfügbar, das kleine Modell antwortet."


@pytest.mark.parametrize("frage,lokal,cloud,cloud_erlaubt,ziel,hinweis", [
    # übersprungen: cloud -> Ziel gross
    (SEHR_KOMPLEX, GROSS, {}, True, "gross",
     "Kein Cloud-Modell verfügbar, das große lokale Modell antwortet."),
    # übersprungen: gross -> Ziel cloud
    (KOMPLEX, NUR_KLEIN, CLOUD, True, "cloud",
     "Kein großes lokales Modell installiert, das Cloud-Modell antwortet."),
    # übersprungen: gross -> Ziel klein (Cloud nicht erlaubt zählt nicht als übersprungen)
    (SEHR_KOMPLEX, NUR_KLEIN, CLOUD, False, "klein",
     "Kein großes lokales Modell installiert, das kleine Modell antwortet."),
    (KOMPLEX, NUR_KLEIN, CLOUD, False, "klein",
     "Kein großes lokales Modell installiert, das kleine Modell antwortet."),
    # übersprungen: cloud + gross -> Ziel klein
    (SEHR_KOMPLEX, NUR_KLEIN, {}, True, "klein",
     "Weder Cloud- noch großes lokales Modell verfügbar, das kleine Modell antwortet."),
])
def test_hinweis_wird_aus_den_uebersprungenen_stufen_gebildet(monkeypatch, frage, lokal, cloud,
                                                                 cloud_erlaubt, ziel, hinweis):
    sizes = {n: (30.0 if n.startswith("gross") else 120.0 if n.startswith("cloud") else 2.0 if n.endswith("2b") else 3.0)
             for n in lokal}
    sizes.update({n: 120.0 for n in cloud})
    _modelle(monkeypatch, lokal, cloud, sizes)
    r = model_router.waehlen(frage, BASIS, cloud_erlaubt=cloud_erlaubt)
    assert r.ziel == ziel
    assert r.hinweis == hinweis


def test_cloud_kommt_nie_heraus_ohne_erlaubnis_auch_mit_vorgabe(monkeypatch):
    _modelle(monkeypatch, NUR_KLEIN, CLOUD, SIZES)
    monkeypatch.setattr(config, "ROUTER_CLOUD_MODEL", "cloud:120b")
    for frage in ("Hallo!", KOMPLEX, SEHR_KOMPLEX):
        r = model_router.waehlen(frage, BASIS, cloud_erlaubt=False)
        assert r.ziel != "cloud" and "cloud" not in r.agent and "cloud" not in r.chat


def test_grosses_modell_ohne_tools_agent_klein_chat_gross(monkeypatch):
    lokal = {"klein:2b": ["completion", "tools"], "gross:30b": ["completion"]}
    sizes = {"klein:2b": 2.0, "gross:30b": 30.0}
    _modelle(monkeypatch, lokal, {}, sizes)
    r = model_router.waehlen(KOMPLEX, BASIS, cloud_erlaubt=False)
    assert r.ziel == "gross" and r.chat == "gross:30b" and r.agent == "klein:2b"


def test_modell_ohne_groessenangabe_zaehlt_nicht_als_gross(monkeypatch):
    lokal = {"klein:2b": ["completion", "tools"], "unbekannt:latest": ["completion", "tools"]}
    _modelle(monkeypatch, lokal, {}, {"klein:2b": 2.0})
    assert model_router.waehlen(KOMPLEX, BASIS, cloud_erlaubt=False).ziel == "klein"


def test_grosses_mit_tools_hat_vorrang_vor_groesserem_ohne_tools(monkeypatch):
    lokal = {"g1:30b": ["completion"], "g2:20b": ["completion", "tools"], "klein:2b": ["completion", "tools"]}
    sizes = {"g1:30b": 30.0, "g2:20b": 20.0, "klein:2b": 2.0}
    _modelle(monkeypatch, lokal, {}, sizes)
    r = model_router.waehlen(KOMPLEX, BASIS, cloud_erlaubt=False)
    assert r.ziel == "gross" and r.chat == "g2:20b"


def test_feste_modellvorgaben_werden_beachtet(monkeypatch):
    _modelle(monkeypatch, GROSS, CLOUD, GROSS_SIZES)
    monkeypatch.setattr(config, "ROUTER_SMALL_MODEL", "klein:3b")
    monkeypatch.setattr(config, "ROUTER_LARGE_MODEL", "gross:30b")
    monkeypatch.setattr(config, "ROUTER_CLOUD_MODEL", "cloud:120b")
    assert model_router.waehlen("Hallo!", BASIS, True).chat == "klein:3b"
    r = model_router.waehlen(KOMPLEX, BASIS, True)
    assert r.chat == "gross:30b"
    r = model_router.waehlen(SEHR_KOMPLEX, BASIS, True)
    assert r.chat == "cloud:120b"


def test_vorgabe_nicht_installiert_faellt_auf_automatik_zurueck(monkeypatch):
    _modelle(monkeypatch, NUR_KLEIN, CLOUD, SIZES)
    monkeypatch.setattr(config, "ROUTER_SMALL_MODEL", "gibt-es-nicht:9b")
    monkeypatch.setattr(config, "ROUTER_LARGE_MODEL", "gibt-es-nicht:90b")
    monkeypatch.setattr(config, "ROUTER_CLOUD_MODEL", "gibt-es-nicht:900b")
    assert model_router.waehlen("Hallo!", BASIS, True).chat == "klein:2b"
    assert model_router.waehlen(KOMPLEX, BASIS, True).chat == "cloud:120b"


def test_ohne_lokale_modelle_gilt_basis(monkeypatch):
    _modelle(monkeypatch, {}, CLOUD, {})
    r = model_router.waehlen(KOMPLEX, BASIS, cloud_erlaubt=True)
    assert r.ziel == "einstellungen" and r.agent == "basis-agent" and r.chat == "basis-chat"
    assert "Ollama nicht erreichbar" in r.hinweis


def test_router_default_ist_standardmaessig_an():
    """Default "true" (Einlesen wie AD_ENABLED: 1/true/yes/ja/on)."""
    assert config.ROUTER_DEFAULT is True
