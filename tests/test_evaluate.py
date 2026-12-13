"""Antwortvergleich (--mode eval): Fragenkatalog lesen und Stichworte bewerten."""
import json

import pytest

from Agents import evaluate


def test_stichwort_anteil_zaelt_gross_und_kleinschreibung():
    anteil, gefunden, fehlend = evaluate.stichwort_anteil("Die Frühstückspauschale beträgt 6 Euro.",
                                                          ["frühstück", "EURO", "miete"])
    assert anteil == pytest.approx(2 / 3)
    assert gefunden == ["frühstück", "EURO"] and fehlend == ["miete"]
    assert evaluate.stichwort_anteil("", [])[0] == 1.0  # ohne Erwartungen: nichts zu bemängeln


def test_fragenkatalog_geladen_und_geprueft(tmp_path):
    datei = tmp_path / "fragen.json"
    datei.write_text(json.dumps([{"frage": "Was gilt?", "erwarten": ["urlaub"]}], ensure_ascii=False),
                     encoding="utf-8")
    fragen = evaluate.lade_fragen(str(datei))
    assert fragen == [{"frage": "Was gilt?", "erwarten": ["urlaub"]}]

    kaputt = tmp_path / "kaputt.json"
    kaputt.write_text("nur text", encoding="utf-8")
    with pytest.raises(SystemExit):
        evaluate.lade_fragen(str(kaputt))
    with pytest.raises(SystemExit):  # fehlender Katalog: Abbruch mit Anleitung
        evaluate.lade_fragen(str(datei.with_name("fehlt.json")))
    datei.write_text("[]", encoding="utf-8")  # leere Liste ist kein Katalog
    with pytest.raises(SystemExit):
        evaluate.lade_fragen(str(datei))
