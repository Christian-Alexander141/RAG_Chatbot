"""Plugins: Einlesen aus plugins/, Tool-Schema, Fehlerbehandlung, Aufruf durch den Agenten und die Beispiele."""
import json
import sys
import textwrap
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from Agents import chat_agent, plugins
from rag_chatpipline import api_server, config

from test_agent_api import ScriptedModel

BEGRUESSUNG = '''
from Agents.plugins import Plugin

from .helfer import GRUSS


class Begruesung(Plugin):
    name = "begruessen"
    label = "Begrüßen"
    description = "Begrüßt eine Person."
    setups = 0

    def setup(self):
        type(self).setups += 1

    def run(self, name: str, laut: bool = False) -> str:
        """Begrüßt.

        Args:
            name: Name der Person.
            laut: Begrüßung in Großbuchstaben.
        """
        if not name:
            raise ValueError("Name fehlt")
        text = f"{GRUSS} {name}"
        return text.upper() if laut else text
'''


def write_plugin(root: Path, folder: str, code: str, **files: str) -> Path:
    path = root / folder
    path.mkdir(parents=True, exist_ok=True)
    (path / "plugin.py").write_text(textwrap.dedent(code), encoding="utf-8")
    for name, content in files.items():
        (path / name).write_text(content, encoding="utf-8")
    return path


def test_discover_reports_ready_and_broken_plugins(workspace):
    root = config.PLUGINS_DIR
    write_plugin(root, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})
    # zweites Plugin mit gleich benannter Hilfsdatei: darf sich nicht mit dem ersten vermischen
    write_plugin(root, "abschied", BEGRUESSUNG.replace('"begruessen"', '"verabschieden"'), **{"helfer.py": 'GRUSS = "Tschüss"\n'})
    write_plugin(root, "kaputt", "def oops(:\n")
    write_plugin(root, "ohne_config", '''
        from Agents.plugins import Plugin

        class OhneConfig(Plugin):
            name = "ohne_config"
            description = "x"
            required_files = ["config.json"]

            def run(self) -> str:
                return "x"
    ''')
    write_plugin(root, "belegt", '''
        from Agents.plugins import Plugin

        class Belegt(Plugin):
            name = "read_file"
            description = "x"

            def run(self) -> str:
                return "x"
    ''')
    write_plugin(root, "abgeschaltet", '''
        from Agents.plugins import Plugin

        class Abgeschaltet(Plugin):
            name = "abgeschaltet"
            description = "x"
            enabled = False

            def run(self) -> str:
                return "x"
    ''')
    (root / "nur_ein_ordner").mkdir()

    statuses = {s.folder: s for s in plugins.statuses()}
    assert set(statuses) == {"begruessung", "abschied", "kaputt", "ohne_config", "belegt", "abgeschaltet"}
    assert statuses["begruessung"].ready and statuses["abschied"].ready
    assert "fehlerhaft" in statuses["kaputt"].message
    assert "config.json" in statuses["ohne_config"].message
    assert "vergeben" in statuses["belegt"].message
    assert "ausgeschaltet" in statuses["abgeschaltet"].message

    tools = {t.name: t for t in plugins.tools()}
    assert set(tools) == {"begruessen", "verabschieden"}
    assert tools["begruessen"].invoke({"name": "Alex"}) == "Hallo Alex"
    assert tools["verabschieden"].invoke({"name": "Kim"}) == "Tschüss Kim"
    assert plugins.labels()["begruessen"] == "Begrüßen"


def test_plugin_names_may_not_shadow_networks(workspace):
    from Agents import neural_networks

    netz = config.NETWORKS_DIR / "netz"
    netz.mkdir(parents=True)
    (netz / "network.py").write_text(textwrap.dedent('''
        from Agents.neural_networks import NeuralNetwork

        class Netz(NeuralNetwork):
            name = "gleicher_name"
            description = "x"

            def predict(self) -> str:
                return "x"
    '''), encoding="utf-8")
    write_plugin(config.PLUGINS_DIR, "plugin", '''
        from Agents.plugins import Plugin

        class GleicherName(Plugin):
            name = "gleicher_name"
            description = "x"

            def run(self) -> str:
                return "x"
    ''')

    statuses = {s.folder: s for s in plugins.statuses()}
    assert "vergeben" in statuses["plugin"].message


def test_tool_schema_comes_from_run_signature_and_docstring(workspace):
    write_plugin(config.PLUGINS_DIR, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})
    tool = plugins.tools()[0]
    schema = tool.tool_call_schema.model_json_schema()

    assert tool.description == "Begrüßt eine Person."
    assert schema["required"] == ["name"]
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["name"]["description"] == "Name der Person."
    assert schema["properties"]["laut"]["default"] is False


def test_errors_go_back_to_the_agent_and_setup_runs_once(workspace):
    write_plugin(config.PLUGINS_DIR, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})
    plugin = plugins.plugins()[0]

    text, artifact = plugins.run(plugin, {"name": ""})
    assert "fehlgeschlagen" in text and "Name fehlt" in text and artifact == {}
    plugins.run(plugin, {"name": "Alex"})
    assert type(plugin).setups == 1


def test_plugin_result_with_image_is_shown_in_chat(workspace):
    write_plugin(config.PLUGINS_DIR, "diagramm", '''
        from Agents.plugins import Plugin, PluginResult

        class Diagramm(Plugin):
            name = "diagramm"
            description = "Zeichnet ein Diagramm."

            def run(self, datei: str) -> PluginResult:
                """Args:
                    datei: Pfad im Workspace.
                """
                quelle = self.workspace_file(datei)
                bild = self.new_image_path()
                bild.write_bytes(quelle.read_bytes())
                return PluginResult("Diagramm erstellt.", bild)
    ''')
    (config.WORKSPACE_DIR / "Uploads" / "werte.png").write_bytes(b"\x89PNG")
    plugin = plugins.plugins()[0]

    text, artifact = plugins.run(plugin, {"datei": "Uploads/werte.png"})
    assert text == "Diagramm erstellt."
    assert (config.IMAGES_DIR / artifact["name"]).read_bytes() == b"\x89PNG"

    text, artifact = plugins.run(plugin, {"datei": "../geheim.txt"})
    assert "außerhalb" in text and artifact == {}


def test_workspace_dir_rejects_escapes(workspace):
    write_plugin(config.PLUGINS_DIR, "speichern", '''
        from Agents.plugins import Plugin

        class Speichern(Plugin):
            name = "speichern"
            description = "Speichert etwas im Workspace."

            def run(self, ordner: str) -> str:
                """Args:
                    ordner: Ordnername im Workspace.
                """
                self.workspace_dir(ordner)
                return "ok"
    ''')
    plugin = plugins.plugins()[0]

    text, _ = plugins.run(plugin, {"ordner": "Berichte"})
    assert text == "ok" and (config.WORKSPACE_DIR / "Berichte").is_dir()
    text, _ = plugins.run(plugin, {"ordner": "../woanders"})
    assert "fehlgeschlagen" in text and "kein einfacher Ordnername" in text


def test_agent_calls_plugin_tool_and_sees_it_in_its_prompt(workspace, vector_store, monkeypatch):
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "get_chat_model", lambda *args: None)
    write_plugin(config.PLUGINS_DIR, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})
    prompts = []

    class Recorder(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            prompts.append(messages[0].content)
            return super()._generate(messages, *args, **kwargs)

    model = Recorder(responses=[
        AIMessage(content="", tool_calls=[{"name": "begruessen", "args": {"name": "Alex"}, "id": "p1"}]),
        AIMessage(content="Hallo Alex, schön, dass du da bist."),
    ])
    events = list(chat_agent.chat_stream("Begrüße Alex", agent=chat_agent.build_agent(model=model)))

    tool_end = next(e for e in events if e["event"] == "tool_end")
    assert tool_end["name"] == "begruessen" and tool_end["output"] == "Hallo Alex"
    assert events[-1]["result"]["text"] == "Hallo Alex, schön, dass du da bist."
    assert "begruessen: Begrüßt eine Person." in prompts[0]
    assert "Plugins (als Tools)" in prompts[0]


def test_cli_lists_plugins_and_runs_one(workspace, capsys):
    write_plugin(config.PLUGINS_DIR, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})

    assert plugins.cli("begruessen", '{"name": "Kim", "laut": true}') == 0
    output = capsys.readouterr().out
    assert "begruessen" in output and "bereit" in output and "HALLO KIM" in output
    assert plugins.cli("begruessen", '{"falsch": 1}') == 1


def test_plugins_can_be_disabled_via_settings(workspace):
    write_plugin(config.PLUGINS_DIR, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})
    assert [t.name for t in plugins.tools()] == ["begruessen"]
    assert "begruessen" in plugins.prompt_section()

    plugins.set_enabled("begruessen", False)
    assert plugins.tools() == [] and plugins.plugins() == []
    assert "begruessen" not in plugins.prompt_section()
    assert plugins.labels()["begruessen"] == "Begrüßen"  # Einstellungen zeigen das Label trotzdem
    status = {s.folder: s for s in plugins.statuses()}["begruessung"]
    assert status.ready and "deaktiviert" in status.message
    assert plugins.find("begruessen") is not None  # zum direkten Testen (--plugin) bleibt es aufrufbar

    plugins.set_enabled("begruessen", True)
    assert [t.name for t in plugins.tools()] == ["begruessen"]


def test_disabled_setting_survives_reload_and_agents_rebuild(workspace):
    write_plugin(config.PLUGINS_DIR, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})
    chat_agent._agents["dummy"] = object()

    plugins.set_enabled("begruessen", False)
    plugins.reset()
    assert plugins.tools() == []  # auch nach dem Neuladen deaktiviert

    plugins.set_enabled("begruessen", True)
    assert len(plugins.tools()) == 1
    chat_agent.reset_agents()
    assert not chat_agent._agents  # der nächste Chat bindet die aktuelle Tool-Auswahl neu ein


def test_plugins_can_be_limited_to_ad_groups(workspace):
    write_plugin(config.PLUGINS_DIR, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})
    write_plugin(config.PLUGINS_DIR, "geheim", '''
        from Agents.plugins import Plugin

        class Geheim(Plugin):
            name = "geheim"
            label = "Geheim"
            description = "Nur für HR."
            groups = ("HR",)

            def run(self) -> str:
                return "streng geheim"
    ''')

    # Ohne AD (groups=None) gilt keine Einschränkung: jeder bekommt alles
    assert [p.name for p in plugins.allowed(None)] == ["begruessen", "geheim"]
    assert [t.name for t in plugins.tools(None)] == ["begruessen", "geheim"]
    # Mit AD: nur Mitglieder der Gruppe bekommen das eingeschränkte Plugin
    assert [p.name for p in plugins.allowed(["hr"])] == ["begruessen", "geheim"]  # Groß-/Kleinschreibung egal
    assert [p.name for p in plugins.allowed(["IT"])] == ["begruessen"]
    assert [t.name for t in plugins.tools(["IT"])] == ["begruessen"]
    assert "geheim" in plugins.prompt_section(["HR"])
    assert "geheim" not in plugins.prompt_section(["IT"])
    # Auch der DN einer Gruppe passt — in beide Richtungen (Plugin mit Name, Nutzer mit DN)
    assert [p.name for p in plugins.allowed(["CN=HR,OU=Gruppen,DC=firma,DC=local"])] == ["begruessen", "geheim"]
    write_plugin(config.PLUGINS_DIR, "geheim_dn", '''
        from Agents.plugins import Plugin

        class GeheimDN(Plugin):
            name = "geheim_dn"
            description = "Nur für HR."
            groups = ("CN=HR,OU=Gruppen,DC=firma,DC=local",)

            def run(self) -> str:
                return "streng geheim"
    ''')
    plugins.reset()  # das neue Plugin erscheint erst nach dem Neuladen
    assert [p.name for p in plugins.allowed(["hr"])] == ["begruessen", "geheim", "geheim_dn"]
    # Der Status nennt die Einschränkung (für --mode plugins und die Einstellungen)
    status = {s.folder: s for s in plugins.statuses()}["geheim"]
    assert status.ready and "HR" in status.message


def test_agent_gets_only_allowed_plugin_tools(workspace, vector_store, monkeypatch):
    """Der Agent eines Nutzers ohne Berechtigung bekommt das Plugin weder als Tool noch im Prompt."""
    monkeypatch.setattr(chat_agent.knowledge_base, "_vector_store", vector_store)
    monkeypatch.setattr(chat_agent, "get_chat_model", lambda *args: None)
    write_plugin(config.PLUGINS_DIR, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})
    write_plugin(config.PLUGINS_DIR, "geheim", '''
        from Agents.plugins import Plugin

        class Geheim(Plugin):
            name = "geheim"
            description = "Nur für HR."
            groups = ("HR",)

            def run(self) -> str:
                return "streng geheim"
    ''')
    prompts = []

    class Recorder(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            prompts.append(messages[0].content)
            return super()._generate(messages, *args, **kwargs)

    model = Recorder(responses=[AIMessage(content="Erledigt.")])
    events = list(chat_agent.chat_stream(
        "Test", agent=chat_agent.build_agent(model=model, plugin_groups=["IT"]), groups=["IT"]))

    assert events[-1]["result"]["text"] == "Erledigt."
    assert "begruessen" in prompts[0]
    assert "geheim" not in prompts[0]


def test_api_lists_plugins_for_the_menu(workspace):
    """GET /plugins liefert das Menü der Oberfläche: aktive Plugins mit den Argumenten aus run()."""
    write_plugin(config.PLUGINS_DIR, "begruessung", BEGRUESSUNG, **{"helfer.py": 'GRUSS = "Hallo"\n'})
    write_plugin(config.PLUGINS_DIR, "aus", '''
        from Agents.plugins import Plugin

        class Aus(Plugin):
            name = "ausgeschaltet"
            description = "x"

            def run(self) -> str:
                return "x"
    ''')
    plugins.set_enabled("ausgeschaltet", False)

    client = TestClient(api_server.app)
    reply = client.get("/plugins")
    assert reply.status_code == 200
    infos = {info["name"]: info for info in reply.json()}
    assert set(infos) == {"begruessen"}  # abgeschaltete fehlen; ohne AD sind alle Gruppen erlaubt

    args = {a["name"]: a for a in infos["begruessen"]["arguments"]}
    assert args["name"]["required"] and args["name"]["type"] == "string"
    assert args["name"]["description"] == "Name der Person."
    assert args["name"]["title"] == "Name"  # lesbarer Titel für das Formular der Oberfläche
    assert args["laut"]["type"] == "boolean" and args["laut"]["default"] is False
    assert not args["laut"]["required"]


def test_shipped_example_plugins_are_ready_and_run(workspace, monkeypatch):
    """Die Beispiel-Plugins aus plugins/ müssen ohne Nacharbeit funktionieren."""
    monkeypatch.setattr(config, "PLUGINS_DIR", config.ROOT / "plugins")
    plugins.reset()

    statuses = {s.folder: s for s in plugins.statuses()}
    assert statuses["email_entwurf"].ready and statuses["vertrieb_leads"].ready
    assert statuses["arbeitsvertraege"].ready  # Beispiel für Gruppen-Einschränkung
    assert "HR" in statuses["arbeitsvertraege"].message
    # Outlook-Plugin braucht den Zugang im Plugin-Ordner: ohne zugang.json wird es nicht angeboten
    # (lokal ausgefüllte Zugänge, die nicht im Repository liegen, machen es einsatzbereit)
    assert statuses["outlook_mails"].ready or "zugang.json" in statuses["outlook_mails"].message

    vertrieb = next(p for p in plugins.plugins() if p.name == "vertrieb_leads")
    text, _ = plugins.run(vertrieb, {"aktion": "anlegen", "firma": "Müller GmbH", "quelle": "Messe"})
    assert "Lead 1" in text
    text, _ = plugins.run(vertrieb, {"aktion": "auflisten"})
    assert "Müller GmbH" in text
    text, _ = plugins.run(vertrieb, {"aktion": "abschliessen", "nummer": 1, "ergebnis": "gewonnen"})
    assert "gewonnen" in text

    email = next(p for p in plugins.plugins() if p.name == "email_entwurf")
    text, _ = plugins.run(email, {"empfaenger": "kunde@firma.de", "betreff": "Angebot", "inhalt": "Guten Tag"})
    assert "Emails/" in text
    entwuerfe = list((config.WORKSPACE_DIR / "Emails").glob("*.eml"))
    assert len(entwuerfe) == 1

    # Beispiel für Gruppen-Einschränkung: ohne AD darf jeder, mit AD nur die Gruppe HR
    assert "arbeitsvertraege" not in {p.name for p in plugins.allowed(["IT"])}
    vertraege = next(p for p in plugins.plugins() if p.name == "arbeitsvertraege")
    text, _ = plugins.run(vertraege, {"datei": ""})
    assert "keine Verträge" in text


# === Beispiel-Plugin outlook_mails: E-Mails des angemeldeten Nutzers aus Outlook (lokal, ohne Netz) ===
OUTLOOK_ZUGANG = json.dumps({
    "server": "https://exchange.test.local/EWS/Exchange.asmx",
    "benutzer": "TEST\\svc-chatbot",
    "passwort": "geheim",
    "email_domaine": "test.local",
    "standard_postfach": "chatbot@test.local",
})


def kopiere_outlook_plugin(zugang: str | None = None) -> Path:
    """Legt das echte Plugin aus plugins/outlook_mails im isolierten Plugin-Ordner der Tests an."""
    quelle = config.ROOT / "plugins" / "outlook_mails" / "plugin.py"
    ordner = config.PLUGINS_DIR / "outlook_mails"
    ordner.mkdir(parents=True, exist_ok=True)
    (ordner / "plugin.py").write_text(quelle.read_text(encoding="utf-8"), encoding="utf-8")
    if zugang is not None:
        (ordner / "zugang.json").write_text(zugang, encoding="utf-8")
    plugins.reset()
    return ordner


def outlook_modul():
    import importlib

    return importlib.import_module("user_plugins.outlook_mails.plugin")


def test_outlook_plugin_wird_erst_mit_zugang_angeboten(workspace):
    """ohne zugang.json: Status nennt die fehlende Datei; mit: Plugin und Tool-Argumente sind einsatzbereit."""
    kopiere_outlook_plugin()
    status = {s.folder: s for s in plugins.statuses()}["outlook_mails"]
    assert not status.ready and "zugang.json" in status.message
    assert "outlook_mails" not in {p.name for p in plugins.plugins()}

    kopiere_outlook_plugin(OUTLOOK_ZUGANG)
    status = {s.folder: s for s in plugins.statuses()}["outlook_mails"]
    assert status.ready

    tool = {t.name: t for t in plugins.tools()}["outlook_mails"]
    schema = tool.tool_call_schema.model_json_schema()
    argumente = schema["properties"]
    assert set(argumente) == {"anzahl", "ungelesen", "suchbegriff"}
    assert argumente["ungelesen"]["type"] == "boolean" and "ungelesen" not in schema.get("required", [])
    assert "Betreff" in argumente["suchbegriff"]["description"]  # der Agent erfährt, worin gesucht wird


def test_outlook_plugin_liest_postfach_des_angemeldeten_nutzers(workspace, monkeypatch):
    kopiere_outlook_plugin(OUTLOOK_ZUGANG)
    plugin = next(p for p in plugins.plugins() if p.name == "outlook_mails")
    modul = outlook_modul()
    gesehen = {}

    def fake_abholen(zugang, postfach, anzahl, ungelesen):
        gesehen.update(postfach=postfach, anzahl=anzahl, ungelesen=ungelesen)
        return [
            {"absender": "Müller GmbH <info@mueller.de>", "betreff": "Angebot Sommer",
             "zeit": "11.06.2025 09:14", "text": "Der neue Preis beträgt 100 Euro."},
            {"absender": "Kollege <c@firma.de>", "betreff": "Re: Angebot",
             "zeit": "10.06.2025 18:02", "text": "Sehr gut."},
        ]

    monkeypatch.setattr(modul, "_abholen", fake_abholen)
    # AD-Anmeldung: die E-Mail-Adresse aus dem AD bestimmt das Postfach — kein Tool-Aufruf kann es wechseln
    monkeypatch.setattr(modul, "_angemeldeter_nutzer", lambda: ("mmueller", "m.mueller@firma.de"))

    text, _ = plugins.run(plugin, {"anzahl": 5})
    assert gesehen["postfach"] == "m.mueller@firma.de" and gesehen["anzahl"] == 5
    assert gesehen["ungelesen"] is False
    assert "Angebot Sommer" in text and "100 Euro" in text and "m.mueller@firma.de" in text

    text, _ = plugins.run(plugin, {"ungelesen": True, "suchbegriff": "Sommer"})
    assert gesehen["ungelesen"] is True and gesehen["anzahl"] == 100  # bei Suche mehr Kandidaten holen
    assert "Kollege" not in text  # Suchbegriff filtert Betreff, Absender und Text

    # Anzahl wird gekappt, egal was der Agent übergibt
    plugins.run(plugin, {"anzahl": 100})
    assert gesehen["anzahl"] == 25


def test_outlook_plugin_ohne_anmeldung_nimmt_standard_postfach(workspace, monkeypatch):
    kopiere_outlook_plugin(OUTLOOK_ZUGANG)
    plugin = next(p for p in plugins.plugins() if p.name == "outlook_mails")
    modul = outlook_modul()
    gesehen = {}

    def fake_abholen(zugang, postfach, anzahl, ungelesen):
        gesehen["postfach"] = postfach
        return []

    monkeypatch.setattr(modul, "_abholen", fake_abholen)
    monkeypatch.setattr(modul, "_angemeldeter_nutzer", lambda: ("", ""))  # z. B. Kommandozeile
    text, _ = plugins.run(plugin, {})
    assert gesehen["postfach"] == "chatbot@test.local"
    assert "Keine passenden E-Mails" in text

    # Name ohne AD-Adresse: Postfach wird aus Name und E-Mail-Domain der Zugang gebaut
    monkeypatch.setattr(modul, "_angemeldeter_nutzer", lambda: ("TEST\\mueller", ""))
    plugins.run(plugin, {})
    assert gesehen["postfach"] == "mueller@test.local"


def test_outlook_plugin_meldet_fehlerhafte_zugangsdatei(workspace):
    for zugang, fehler in [
        ("{} server", "kein gültiges JSON"),
        ('{"benutzer": "x", "passwort": "y"}', "'server' fehlt"),
        ('{"server": "exchange", "benutzer": "x", "passwort": "y"}', "EWS-Adresse"),
    ]:
        kopiere_outlook_plugin(zugang)
        plugin = next(p for p in plugins.plugins() if p.name == "outlook_mails")
        text, _ = plugins.run(plugin, {})
        assert "fehlgeschlagen" in text and fehler in text, (fehler, text)
