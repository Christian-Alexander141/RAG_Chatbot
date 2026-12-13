"""Beispielfragen für den Chatstart: richten sich nach Dokumenten, Plugins und Bildmodell."""
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ui"))

import example_questions  # noqa: E402
from Agents import models, plugins  # noqa: E402
from rag_chatpipline import knowledge_base  # noqa: E402


def plugin_schreiben(name: str, beispiele: str = "()", gruppen: str = "()"):
    """Legt ein Test-Plugin in das isolierte Plugin-Verzeichnis der Tests (siehe conftest.py)."""
    ordner = plugins.config.PLUGINS_DIR / name
    ordner.mkdir(parents=True, exist_ok=True)
    (ordner / "plugin.py").write_text(textwrap.dedent(f"""
        from Agents.plugins import Plugin

        class TestPlugin(Plugin):
            name = "{name}"
            label = "{name}"
            description = "Test-Plugin {name}."
            beispiele = {beispiele}
            groups = {gruppen}

            def run(self, text: str = "") -> str:
                '''Args:
                    text: beliebig.
                '''
                return "ok"
    """), encoding="utf-8")
    plugins.reset()
    return name


def test_dokument_aus_wissensbasis_als_beispiel(monkeypatch):
    monkeypatch.setattr(knowledge_base, "list_sources",
                        lambda: {"Reisekostenrichtlinie.pdf": 4, "Urlaubsantrag.docx": 2})
    monkeypatch.setattr(models, "image_models", lambda: [])
    fragen = example_questions.build()
    assert fragen[0] == "Gib mir Urlaubsantrag"  # der kürzeste Name gewinnt


def test_ohne_dokumente_kein_dokument_chip(monkeypatch):
    monkeypatch.setattr(knowledge_base, "list_sources", lambda: {})
    monkeypatch.setattr(models, "image_models", lambda: [])
    assert example_questions.build() == ["Was kannst du für mich tun?"]


def test_wissensbasis_nicht_erreichbar_fallt_auf_die_fallback_frage_zurueck(monkeypatch):
    def kaputt():
        raise RuntimeError("Qdrant weg")

    monkeypatch.setattr(knowledge_base, "list_sources", kaputt)
    monkeypatch.setattr(models, "image_models", lambda: [])
    assert example_questions.build() == ["Was kannst du für mich tun?"]


def test_lange_dokumentnamen_kein_chip(monkeypatch):
    monkeypatch.setattr(knowledge_base, "list_sources",
                        lambda: {"Q3_2026_verkaufszahlen_nach_region_final_v2.xlsx": 1})
    monkeypatch.setattr(models, "image_models", lambda: [])
    assert example_questions.build() == ["Was kannst du für mich tun?"]


def test_plugin_beispiele_und_gruppen(monkeypatch):
    monkeypatch.setattr(knowledge_base, "list_sources", lambda: {})
    monkeypatch.setattr(models, "image_models", lambda: [])
    plugin_schreiben("eins", beispiele='("Fasse meine Mails zusammen",)')
    plugin_schreiben("zwei", beispiele='("Lege einen Lead an",)')
    plugin_schreiben("nur_hr", beispiele='("Lies die Verträge vor",)', gruppen='("HR",)')

    fragen = example_questions.build()
    assert "Fasse meine Mails zusammen" in fragen and "Lege einen Lead an" in fragen

    assert "Lies die Verträge vor" not in example_questions.build(groups=("IT",))
    assert "Lies die Verträge vor" in example_questions.build(groups=("HR",))
    assert "Lies die Verträge vor" in example_questions.build()  # ohne AD gilt keine Einschränkung


def test_maximal_fuenf_beispiele_mit_bildwunsch_zuletzt(monkeypatch):
    monkeypatch.setattr(knowledge_base, "list_sources", lambda: {"Reisekostenrichtlinie.pdf": 1})
    monkeypatch.setattr(models, "image_models", lambda: ["FLUX.2-klein-4B"])
    for nummer in range(6):
        plugin_schreiben(f"plugin{nummer}", beispiele=f'("Frage {nummer}",)')
    fragen = example_questions.build()
    assert len(fragen) == 5
    assert fragen[0] == "Gib mir Reisekostenrichtlinie"
    assert fragen[-1] == "Erstelle ein Bild von einem Zahnrad in einem CAD-Programm"
    assert fragen[1:4] == ["Frage 0", "Frage 1", "Frage 2"]  # ein Beispiel je Plugin, dann Schluss


def test_ohne_bildmodell_kein_bildwunsch(monkeypatch):
    monkeypatch.setattr(knowledge_base, "list_sources", lambda: {})
    monkeypatch.setattr(models, "image_models", lambda: [])
    plugin_schreiben("eins", beispiele='("Frage 1?",)')
    assert example_questions.build() == ["Frage 1?"]
