import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "src" / "ui"
sys.path.insert(0, str(UI_DIR))

import chat_optionen  # noqa: E402


def test_modul_importiert_kein_chainlit():
    """chat_optionen importiert kein chainlit (ein Import legte im Arbeitsordner .chainlit/ an)."""
    code = (f"import sys; sys.path.insert(0, {str(UI_DIR)!r}); import chat_optionen; "
            "sys.exit(1 if 'chainlit' in sys.modules else 0)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.parametrize("modes,bisher,erwartet", [
    ({"firmenwissen": "an"}, True, True),
    ({"firmenwissen": "an"}, False, True),
    ({"firmenwissen": "aus"}, True, False),
    ({"firmenwissen": "aus"}, False, False),
    (None, True, True),            # keine Modes (z. B. Spracheingabe): Sitzungswert bleibt
    (None, False, False),
    ({}, False, False),
    ({"firmenwissen": "unbekannt"}, True, True),   # unbekannter Wert: bleibt bisher
    ({"firmenwissen": "unbekannt"}, False, False),
    ({"anderer_mode": "an"}, True, True),          # anderer Mode-Eintrag: bleibt bisher
])
def test_rag_aus_modes(modes, bisher, erwartet):
    assert chat_optionen.rag_aus_modes(modes, bisher) is erwartet


def test_routing_text_einfach_ohne_gruende_und_hinweis():
    text = chat_optionen.routing_text({"stufe": "einfach", "ziel": "klein", "agent": "klein:2b",
                                        "chat": "klein:2b", "gruende": [], "hinweis": ""})
    assert text == "Einfache Frage → kleines lokales Modell `klein:2b`"


def test_routing_text_komplex_mit_gruenden_und_hinweis():
    text = chat_optionen.routing_text({"stufe": "komplex", "ziel": "gross", "agent": "mistral-small:24b",
                                        "chat": "mistral-small:24b", "gruende": ["Analyse", "lang"],
                                        "hinweis": "Kein Cloud-Modell verfügbar, das große lokale Modell antwortet."})
    assert text == ("Komplexe Frage (Analyse, lang) → großes lokales Modell `mistral-small:24b`\n"
                    "Kein Cloud-Modell verfügbar, das große lokale Modell antwortet.")


@pytest.mark.parametrize("ziel,erwartet", [
    ("klein", "kleines lokales Modell"),
    ("gross", "großes lokales Modell"),
    ("cloud", "Cloud-Modell (fremder Server)"),
    ("einstellungen", "Modelle aus den Einstellungen"),
])
def test_routing_text_alle_ziele(ziel, erwartet):
    text = chat_optionen.routing_text({"stufe": "sehr_komplex", "ziel": ziel, "agent": "m:1b",
                                        "chat": "m:1b", "gruende": ("Code/Rechnen",), "hinweis": ""})
    assert text == f"Sehr komplexe Frage (Code/Rechnen) → {erwartet} `m:1b`"


def test_routing_text_mit_zwei_modellen_und_ohne_hinweis():
    text = chat_optionen.routing_text({"stufe": "komplex", "ziel": "gross", "agent": "klein:2b",
                                        "chat": "gross:30b", "gruende": ["Analyse"], "hinweis": ""})
    assert text == ("Komplexe Frage (Analyse) → großes lokales Modell `gross:30b`\n"
                    "Werkzeuge: `klein:2b`, Antwort: `gross:30b`")


def test_routing_text_stufe_ohne_sondertext_faellt_auf_rohen_wert_zurueck():
    text = chat_optionen.routing_text({"stufe": "neu:9", "ziel": "klein", "agent": "a", "chat": "a",
                                        "gruende": [], "hinweis": ""})
    assert text == "neu:9 → kleines lokales Modell `a`"


def test_chainlit_app_import_smoke_test_im_subprozess(tmp_path):
    """Smoke-Test für chainlit_app als Subprozess: sonst bemerkt kein Test einen kaputten Import.
    Läuft mit cwd=tmp_path (damit .chainlit/ dort landet) und MEMORY_DIR/WORKSPACE_DIR unter tmp_path;
    startet keinen Server und ruft kein Ollama auf."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(UI_DIR)
    env["MEMORY_DIR"] = str(tmp_path / "memory")
    env["WORKSPACE_DIR"] = str(tmp_path / "workspace")
    code = (
        "import chainlit_app\n"
        "assert '\\\\n' not in chainlit_app.HELP\n"
        "assert '\\n- **Firmenwissen an/aus:**' in chainlit_app.HELP\n"
        "assert chainlit_app.chat_optionen.FIRMENWISSEN == 'firmenwissen'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
