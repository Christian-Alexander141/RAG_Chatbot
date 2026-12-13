"""Feedback-Knöpfe und Wissenslücken: Speichern, Endpunkt, Protokollierung im Chat, Auswertung."""
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from Agents import chat_agent, evaluate, feedback
from rag_chatpipline import api_server, config


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture(autouse=True)
def no_real_chat_model(monkeypatch):
    """Tests laden nie echte Ollama-Modelle; ohne Chat-Modell antwortet der Agent direkt."""
    monkeypatch.setattr(chat_agent, "get_chat_model", lambda *args: None)


def _luecken_datei():
    return config.MEMORY_DIR / feedback.LUCKEN_DATEI


def test_feedback_und_luecken_landen_ohne_nutzernamen_in_memory():
    feedback.log_feedback("schlecht", "Wie hoch ist die Miete?", "12 Euro.", "Antwort ungenau", "chat-1")
    feedback.log_luecke("Wie hoch ist die Miete?")

    eintraege = feedback.lade_feedback()
    assert len(eintraege) == 1 and eintraege[0]["bewertung"] == "schlecht"
    assert eintraege[0]["frage"] == "Wie hoch ist die Miete?" and eintraege[0]["antwort"] == "12 Euro."
    assert eintraege[0]["grund"] == "Antwort ungenau" and eintraege[0]["chat"] == "chat-1"
    assert "zeit" in eintraege[0]
    assert not any("nutzer" in schluessel.lower() for schluessel in eintraege[0])  # anonymisiert
    assert feedback.lade_luecken()[0]["frage"] == "Wie hoch ist die Miete?"


def test_luecken_lassen_sich_abschalten(monkeypatch):
    monkeypatch.setattr(feedback, "protokolliere_luecken", False)
    feedback.log_luecke("Frage?")
    assert feedback.lade_luecken() == [] and not _luecken_datei().exists()

    monkeypatch.setattr(feedback, "protokolliere_luecken", True)
    feedback.log_luecke("Frage?")
    assert len(feedback.lade_luecken()) == 1


def test_feedback_endpunkt_speichert_und_prueft():
    client = TestClient(api_server.app)

    ok = client.post("/feedback", json={"rating": "gut", "question": "Frage?", "answer": "Antwort.", "chatId": "c1"})
    assert ok.status_code == 200 and ok.json() == {"status": "ok"}
    assert feedback.lade_feedback()[0]["bewertung"] == "gut"

    # "schlecht" ohne Begründung: erst die Begründung macht das Feedback auswertbar
    ohne_grund = client.post("/feedback", json={"rating": "schlecht", "question": "Frage?"})
    assert ohne_grund.status_code == 422 and "nicht gepasst" in ohne_grund.json()["detail"]

    ungueltig = client.post("/feedback", json={"rating": "super"})
    assert ungueltig.status_code == 422 and "schlecht" in ungueltig.json()["detail"]

    kritisch = client.post("/feedback", json={"rating": "schlecht", "question": "Frage?", "answer": "Antwort.",
                                               "reason": "Zu ungenau"})
    assert kritisch.status_code == 200
    gespeichert = feedback.lade_feedback()
    assert len(gespeichert) == 2 and gespeichert[1]["grund"] == "Zu ungenau"
    assert json.loads((config.MEMORY_DIR / feedback.FEEDBACK_DATEI).read_text(encoding="utf-8")
                     .splitlines()[-1])["bewertung"] == "schlecht"


def test_erste_frage_ohne_treffer_wird_protokolliert(monkeypatch):
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: "")
    agent = chat_agent.build_agent(model=ScriptedModel(responses=[
        AIMessage(content="Die Miete liegt bei 12 Euro."),
        AIMessage(content="In Hamburg ebenfalls."),
        AIMessage(content="Hallo!"),
    ]))

    erste = chat_agent.chat("Wie hoch ist die Miete in Berlin?", agent=agent, chat_model=None)
    assert "Wissen des Modells" in erste["text"]
    assert [e["frage"] for e in feedback.lade_luecken()] == ["Wie hoch ist die Miete in Berlin?"]

    # Rückfragen zählen nicht: Ihre Antwort kann aus dem Verlauf stammen, nicht aus dem Modellwissen
    chat_agent.chat("Und in Hamburg?", chat_id=erste["chat_id"], agent=agent, chat_model=None)
    assert len(feedback.lade_luecken()) == 1

    # Begrüßungen sind keine Wissensfrage
    chat_agent._histories.clear()
    chat_agent.chat("Hallo", agent=agent, chat_model=None)
    assert len(feedback.lade_luecken()) == 1


def test_antwort_mit_quelle_ist_keine_luecke(monkeypatch):
    dok = "[Quelle: miete.md, Seite 1]\nDie Miete beträgt 12 Euro."
    monkeypatch.setattr(chat_agent, "retrieve_context", lambda query, k=3: dok)
    agent = chat_agent.build_agent(model=ScriptedModel(
        responses=[AIMessage(content="Die Miete beträgt 12 Euro laut miete.md.")]))

    result = chat_agent.chat("Wie hoch ist die Miete?", agent=agent, chat_model=None)
    assert "Quellen: miete.md" in result["text"]
    assert feedback.lade_luecken() == []


def test_wissensbasis_nicht_erreichbar_keine_luecke(monkeypatch):
    def kaputt(query, k=3):
        raise RuntimeError("Qdrant weg")

    monkeypatch.setattr(chat_agent, "retrieve_context", kaputt)
    agent = chat_agent.build_agent(model=ScriptedModel(responses=[AIMessage(content="12 Euro.")]))

    result = chat_agent.chat("Wie hoch ist die Miete in Berlin?", agent=agent, chat_model=None)
    assert "Wissen des Modells" in result["text"]  # der Hinweis bleibt
    assert feedback.lade_luecken() == []  # aber "kein Treffer" ist keine Aussage über die Dokumente


def test_statistik_modus_ohne_ollama(capsys):
    assert evaluate.cli('{"statistik": true}') == 0
    leer = capsys.readouterr().out
    assert "Nutzerfeedback" in leer and "Noch keins" in leer
    assert "Wissenslücken" in leer and "Noch keine protokolliert" in leer

    feedback.log_feedback("gut", "Frage 1?", "Antwort.", "", "c1")
    feedback.log_feedback("schlecht", "Wie hoch ist die Miete?", "12 Euro.", "Zu ungenau", "c2")
    feedback.log_luecke("Wie hoch ist die Miete?")
    feedback.log_luecke("Wie hoch ist die Miete?")
    feedback.log_luecke("Welche IT-Sicherheitsschulung ist Pflicht?")

    assert evaluate.cli('{"statistik": true}') == 0
    ausgabe = capsys.readouterr().out
    assert "1 gute, 1 kritische" in ausgabe
    assert "Zu ungenau" in ausgabe and "Wie hoch ist die Miete?" in ausgabe
    assert "2x  Wie hoch ist die Miete?" in ausgabe
    assert "IT-Sicherheitsschulung" in ausgabe
