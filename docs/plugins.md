# Plugins schreiben: E-Mail-, Vertriebs- und andere Automatisierungen

Plugins erweitern den Chatbot um feste Aufgaben, die kein KI-Wissen im Plugin selbst brauchen: eine
E-Mail als Entwurf ablegen, einen Lead in der Vertriebstabelle erfassen, ein Ticket anlegen, einen
Bericht als Datei schreiben — was immer im Unternehmen ansteht. Das Sprachmodell (der Agent) entscheidet
selbst, wann es ein Plugin aufruft, und übergibt die Werte. Das Plugin selbst ist ganz normale
Python-Logik.

Deshalb passt die Anleitung auch für Entwickler ohne KI-Erfahrung: Wer eine Funktion in Python schreiben
kann, kann ein Plugin schreiben.

## 1. Wie es funktioniert

### Das Plugin wird ein Tool, das Sprachmodell bleibt der Agent

Jedes Plugin liegt in einem eigenen Ordner unter `plugins/` und enthält eine Datei `plugin.py`. Darin
steht eine kleine Klasse, die von `Plugin` erbt:

```
plugins/
  email_entwurf/          # Beispiel-Plugin: E-Mail-Entwürfe
    plugin.py
  vertrieb_leads/         # Beispiel-Plugin: Vertriebs-Leads
    plugin.py
  mein_plugin/            # so sieht ein neues Plugin aus
    plugin.py
```

Beim Start liest der Chatbot alle Plugin-Ordner ein und meldet jedes Plugin als **Tool** am Agenten an.
Das Sprachmodell sieht Name, Beschreibung und die Parameter von `run()` und ruft das Plugin auf, sobald
eine Nutzerfrage dazu passt: „Schreib eine E-Mail an Müller GmbH, Betreff Angebot" ruft `email_entwurf`
mit `empfaenger` und `betreff` auf — ganz ohne dass jemand im Plugin einen Prompt oder ein Modell
anfassen muss.

### Ablauf einer Anfrage

```
Nutzerfrage ("Leg für die Firma Müller einen Lead an")
  -> Sprachmodell wählt das Plugin vertrieb_leads
  -> ruft run(aktion="anlegen", firma="Müller", quelle="Telefon")
  -> Plugin schreibt die Zeile in Vertrieb/leads.csv
  -> Rückgabetext geht an das Sprachmodell
  -> das formuliert die Antwort im Chat
```

### Was das Sprachmodell zu sehen bekommt

Nur `name`, `description` und die Parameter von `run()` mit ihren Beschreibungen aus dem Docstring.
Deshalb gilt:

- **`description`** ist die wichtigste Zeile: Sie muss sagen, wofür das Plugin da ist und wann der Agent
  es nutzen soll — am besten mit Beispielen („Nutze dieses Plugin, wenn der Nutzer eine E-Mail entwerfen
  möchte").
- Jeder **Parameter** bekommt im Docstring (Abschnitt `Args:`) eine Beschreibung, damit der Agent die
  richtigen Werte übergibt.

### Beteiligte Dateien

| Datei | Aufgabe |
|---|---|
| `plugins/<name>/plugin.py` | Das Plugin (Pflicht). Klasse mit `name`, `description`, `run()`. |
| `plugins/<name>/…` | Weitere Dateien des Plugins, z. B. `config.json`. Erreichbar über `self.file("config.json")`. |
| `src/Agents/plugins.py` | Lädt die Plugins und macht sie zu Tools. Hier ist alles geregelt. |
| `docs/plugins.md` | Diese Anleitung. |

## 2. Schnellstart mit den Beispielen

Die mitgelieferten Plugins sind fertige Vorlagen: `email_entwurf` (E-Mails ablegen), `vertrieb_leads`
(Tabelle pflegen), `arbeitsvertraege` (Gruppen-Beschränkung, Abschnitt 8) und `outlook_mails`
(E-Mails aus Outlook, Abschnitt 10):

1. Backend starten: `python main.py`
2. Im Chat probieren: „Leg einen Lead für die Firma Müller GmbH an, Quelle Messe" oder
   „Entwirf eine E-Mail an kunde@firma.de mit dem Betreff Angebot, Text: Guten Tag, …"
3. Ohne Chat testen (siehe Schritt 4): `python main.py --mode plugins`
4. Über die Oberfläche: Das Puzzle-Symbol neben dem Zahnrad (unten am Eingabefeld) öffnet ein Menü
   mit allen für den Nutzer verfügbaren Plugins. Das ausgewählte Plugin bekommt ein Formular mit
   seinen Argumenten; „An den Chat senden" stellt daraus die Nachricht, und der Agent ruft das
   Plugin auf.

## 3. Eigenes Plugin schreiben: Schritt für Schritt

### Schritt 1: Ordner anlegen

```
plugins/ticket_anlegen/plugin.py
```

Der Ordnername ist frei wählbar (kein Punkt oder Unterstrich am Anfang), der Tool-Name im Chat kommt
aber aus `name` in der Klasse.

### Schritt 2: `plugin.py` schreiben

Ein komplettes, minimales Plugin:

```python
from Agents.plugins import Plugin


class TicketAnlegen(Plugin):
    name = "ticket_anlegen"                     # so heißt das Tool im Chat, nur a-z, 0-9 und _
    label = "Ticket anlegen"                    # Anzeige in der Oberfläche (optional)
    description = (                              # das liest das Sprachmodell
        "Legt ein Support-Ticket in der Datei Tickets/tickets.csv an. Nutze dieses Plugin, "
        "wenn der Nutzer ein Problem melden oder ein Ticket erfassen möchte."
    )

    def run(self, titel: str, kunde: str, prio: str = "normal") -> str:
        """Legt ein Ticket an.

        Args:
            titel: Kurzer Titel des Problems.
            kunde: Name des Kunden.
            prio: "niedrig", "normal" oder "hoch".
        """
        ordner = self.workspace_dir("Tickets")
        datei = ordner / "tickets.csv"
        neu = not datei.exists()
        with datei.open("a", encoding="utf-8") as f:
            if neu:
                f.write("titel,kunde,prio\n")
            f.write(f"{titel},{kunde},{prio}\n")
        return f"Ticket '{titel}' für {kunde} mit Priorität {prio} angelegt."
```

Pflicht sind genau drei Dinge:

1. `name` — nur Kleinbuchstaben, Ziffern und Unterstrich, muss mit einem Buchstaben beginnen.
2. `description` — wofür das Plugin da ist und wann es genutzt werden soll.
3. `run()` — führt die Aufgabe aus und gibt Text zurück.

Alles andere (Klasse erben lassen, Einlesen, Tool-Schema, Fehlerbehandlung) übernimmt `Plugin`.

### Schritt 3: Einmalige Vorbereitung mit `setup()` (optional)

Verbindungen oder größere Dateien gehören in `setup()`. Es läuft genau einmal, vor dem ersten `run()`:

```python
def setup(self):
    self.schablonen = self.file("schablonen.txt").read_text(encoding="utf-8")
```

### Schritt 4: Prüfen

```
python main.py --mode plugins
```

Listet alle Plugins mit Status. Ein Fehler im Plugin hält die App nicht auf, er erscheint nur hier und
im Log — genau wie bei den eigenen neuronalen Netzen. Beispiele:

```
OK    email_entwurf    email_entwurf/   bereit
--    kaputt           kaputt/          plugin.py fehlerhaft: SyntaxError: ...
```

Mit `required_files = ["config.json"]` wird ein Plugin erst angeboten, wenn die Datei im Ordner liegt
— nützlich für Einstellungsdateien, die erst ausgefüllt werden müssen.

### Schritt 5: Direkt aufrufen (ohne Chat)

```
python main.py --mode plugins --plugin vertrieb_leads --args '{"aktion": "anlegen", "firma": "Müller GmbH"}'
```

Zeigt zuerst das Tool, wie es das Sprachmodell sieht (Name, Beschreibung, Argumente), und ruft es dann
mit den JSON-Argumenten auf. So lässt sich jedes Plugin wie eine normale Funktion testen.

### Schritt 6: Im Chat testen

Backend starten und im Chat eine Aufgabe stellen, die zur `description` passt. Das Sprachmodell wählt
das Plugin selbst; unter den Arbeitsschritten erscheint der `label`-Name.

## 4. Referenz: die Klasse `Plugin`

### Klassenattribute

| Attribut | Pflicht | Bedeutung |
|---|---|---|
| `name` | ja | Tool-Name im Chat, nur a-z, 0-9 und `_`, beginnt mit Buchstabe. |
| `label` | nein | Anzeigename in der Oberfläche. Leer = `name`. |
| `beispiele` | nein | Beispielfragen, die der Chatstart als klickbare Chips anbietet, z. B. `("Fasse meine Mails zusammen",)`. Leer = keine. |
| `description` | ja | Wofür das Plugin da ist und wann der Agent es aufrufen soll. |
| `required_files` | nein | Dateien im Plugin-Ordner, ohne die das Plugin nicht angeboten wird. |
| `enabled` | nein | `False` = Plugin wird nicht angeboten (Abschalten im Code). Ohne Codeänderung geht das auch in der Oberfläche, siehe Abschnitt 7. |
| `groups` | nein | AD-Gruppen, deren Mitglieder das Plugin nutzen dürfen, z. B. `("HR",)`. Leer = alle. Siehe Abschnitt 8. |

### Methoden

| Methode | Pflicht | Bedeutung |
|---|---|---|
| `run(self, …)` | ja | Führt die Aufgabe aus. Parameter werden zu Tool-Argumenten. Rückgabe: Text oder `PluginResult`. |
| `setup(self)` | nein | Läuft einmal vor dem ersten `run()`, z. B. für Verbindungen oder Dateien. |
| `self.file(name)` | – | Pfad einer Datei im Plugin-Ordner. |
| `self.workspace_file(path)` | – | Datei aus dem Workspace lesen (lehnt Pfade außerhalb ab). |
| `self.workspace_dir(name)` | – | Ordner im Workspace anlegen/besorgen, z. B. für Ausgabedateien. |
| `self.new_image_path(suffix)` | – | Dateiname im Bilderordner, für Diagramme mit `PluginResult`. |

### Parameter von `run()` werden Tool-Argumente

Typangaben und der Docstring (Abschnitt `Args:`) bestimmen, was das Sprachmodell übergeben kann und
wie die Werte in Python ankommen. Fehlende Argumente mit Standardwert sind optional.

```python
def run(self, empfaenger: str, betreff: str, inhalt: str = "") -> str:
    """Legt einen E-Mail-Entwurf an.

    Args:
        empfaenger: E-Mail-Adresse des Empfängers.
        betreff: Betreffzeile der E-Mail.
        inhalt: Der Text der E-Mail.
    """
```

### Rückgabewerte

- `str` — der Text geht an das Sprachmodell, das daraus die Antwort im Chat formuliert. Also Ergebnis
  melden, nicht nur „ok": `f"E-Mail-Entwurf gespeichert: Emails/{datei.name}"`.
- `PluginResult(text, bild)` — zusätzlich ein Bild (PNG, JPG), das dem Nutzer im Chat angezeigt wird,
  z. B. ein Diagramm:

```python
from Agents.plugins import PluginResult

bild = self.new_image_path()
# ... Diagramm in den Pfad schreiben ...
return PluginResult("Umsatz pro Quartal als Diagramm erstellt.", bild)
```

### Fehler

Fehler in `run()` (auch unbeabsichtigte) fängt der Lader ab: Das Sprachmodell bekommt eine Meldung wie
`Das Plugin 'ticket_anlegen' ist fehlgeschlagen: ValueError: …` und kann sie im Chat offen sagen. Die
App läuft weiter. Zusätzliche Prüfungen (wie fehlende Pflichtfelder) kann das Plugin selbst vornehmen
und einen verständlichen Text zurückgeben — siehe `vertrieb_leads`.

### Gleichzeitige Aufrufe

Pro Plugin läuft immer nur ein `run()` gleichzeitig; Warteschlange bildet der Lader. Wer selbst
Zustände im Plugin hält, braucht sich also nicht um Absicherung zu kümmern.

## 5. Eingaben: Wie Werte und Dateien zum Plugin kommen

- **Werte aus der Nachricht** (Namen, Zahlen, Betreffzeilen) übergibt das Sprachmodell als Parameter
  von `run()`.
- **Dateien** (Anhänge aus dem Chat, Dokumente der Wissensbasis) liegen im Workspace. Das Plugin liest
  sie über `self.workspace_file("Uploads/angebot.pdf")` — Pfade außerhalb des Workspace werden abgelehnt.
- **Eigene Dateien des Plugins** (Schablonen, Konfiguration) liegen im Plugin-Ordner:
  `self.file("vorlage.txt")`.

## 6. Ausgaben: Text, Dateien und Bilder

- **Text** an das Sprachmodell: Rückgabewert von `run()`.
- **Dateien** ins Workspace schreiben: `self.workspace_dir("Emails")` gibt einen Ordner im Workspace,
  dort normal mit `pathlib` arbeiten. Der Nutzer kommt über die Dateiansicht an die Dateien.
- **Bilder** im Chat anzeigen: `PluginResult` mit `self.new_image_path()`.

## 7. Plugins an- und abschalten

Es gibt zwei Wege:

- **Im Code** (für Entwickler): `enabled = False` in der Klasse oder `required_files` nicht erfüllt.
  Das Plugin wird gar nicht erst angeboten; der Status steht bei `--mode plugins`.
- **In der Oberfläche** (ohne Codeänderung): Der Dialog *Einstellungen* (Benutzermenü oben rechts) listet
  für jeden Nutzer **alle verfügbaren Plugins** mit ihrem An-/Aus-Zustand auf — so sehen alle, welche
  Automatisierungen es gibt. Der Schalter gilt **für alle Nutzer** und wird in `memory/app_settings.json`
  gespeichert; ändern dürfen ihn mit Active Directory nur Admins, ohne AD jeder.

Abgeschaltete Plugins verschwinden aus dem Werkzeug-Agenten (und aus der Willkommensnachricht); der
Chat nutzt die neue Auswahl ab der nächsten Anfrage, ohne Neustart. Direkt testen lässt sich ein
abgeschaltetes Plugin weiterhin:

```
python main.py --mode plugins --plugin vertrieb_leads --args '{"aktion": "auflisten"}'
```

## 8. Plugins auf Gruppen beschränken (Rollen)

Manche Automatisierungen sind nichts für alle: Ein Plugin, das Arbeitsverträge ausliest, gehört in die
Hände der HR-Abteilung. Dafür bekommt jedes Plugin das Klassenattribut `groups`:

```python
class Arbeitsvertraege(Plugin):
    name = "arbeitsvertraege"
    description = "Liest Arbeitsverträge aus dem Ordner Vertraege des Workspace vor. ..."
    groups = ("HR", "Personal")  # leer oder weggelassen = alle Nutzer
```

Die Regeln:

- **Mit AD-Anmeldung** (`AD_ENABLED=true`): Das Plugin bekommen nur Mitglieder mindestens einer der
  genannten Gruppen. Verglichen wird der Gruppenname oder der DN (Groß-/Kleinschreibung egal); die
  Mitgliedschaft gilt auch über verschachtelte Gruppen. Die Gruppen des Nutzers liest die App bei der
  Anmeldung und laufend nach (`AD_CHECK_SECONDS`): Fällt die Mitgliedschaft weg, greift das sofort.
- **Ohne AD**: keine Einschränkung, jeder bekommt das Plugin.
- **Durchsetzung**: Der Agent des Nutzers bekommt das Plugin gar nicht erst als Tool — das Sprachmodell
  kann es weder sehen noch aufrufen, und es erscheint nicht in der Willkommensnachricht. In den
  Einstellungen steht dabei „Nur für Gruppen: …". Das globale An-/Abschalten (Abschnitt 7) bleibt
  davon unberührt: Beide Regeln müssen erfüllt sein.
- **API-Aufrufe** (`POST /chat`): Mit AD werden die Gruppen aus dem Anmelde-Token aufgelöst; ohne
  Token gibt es nur Plugins ohne Gruppen-Einschränkung.

## 9. Grenzen und Sicherheit

- Der Workspace ist der sichere Bereich für Ein- und Ausgaben. Pfade außerhalb werden abgelehnt.
- Tools, die in fremde Systeme schreiben (echter E-Mail-Versand, CRM-Schnittstellen), brauchen Zugänge
  und Rechte im Zielsystem — als `required_files` hinterlegen und im Unternehmen klären, wer sie
  ausfüllt. Das Beispiel `email_entwurf` legt deshalb nur Entwürfe an.
- Ein Plugin-Name darf keine eingebauten Tools (`read_file`, `write_file`, …) und keine Namen eigener
  neuronaler Netze verwenden; der Status unter `--mode plugins` meldet einen Verstoß.
- Änderungen an einem Plugin übernimmt die App nach einem Neustart; `--mode plugins` zeigt den
  aktuellen Stand.

## 10. Beispiel: Outlook-Mails zusammenfassen (Exchange lokal)

Das Plugin `outlook_mails` liest die neuesten E-Mails aus dem Posteingang des **angemeldeten
Nutzers** vor — die Zusammenfassung schreibt der Chatbot selbst. Der Nutzer fragt einfach:
„Fasse meine letzten 10 E-Mails zusammen“, „Habe ich ungelesene Mails?“ oder
„Was steht in den Mails zum Thema Angebot?“.

Es zeigt zwei Dinge, die viele Firmen-Plugins brauchen: einen **Zugang**, der im Plugin-Ordner
liegt, und die **Identität des Nutzers** zur Laufzeit.

### Zugang hinterlegen: zugang.json

Ohne Zugangsdaten wird das Plugin gar nicht erst angeboten (`required_files`). Die Vorlage
`zugang.beispiel.json` in `plugins/outlook_mails/` nach `zugang.json` kopieren und ausfüllen:

```json
{
  "server": "https://exchange.firma.local/EWS/Exchange.asmx",
  "benutzer": "FIRMA\\svc-chatbot",
  "passwort": "…",
  "email_domaine": "firma.de",
  "standard_postfach": "chatbot@firma.de",
  "zugriff": "impersonation",
  "auth_type": "ntlm"
}
```

- `server`: Die EWS-Adresse des lokalen Exchange-Servers. (Bei Exchange in der Cloud geht das
  nicht — dort fordert Microsoft OAuth2; das Plugin ist für den lokalen Server gedacht.)
- `benutzer`/`passwort`: Ein Dienstkonto, das die Postfächer lesen darf. Dafür dem Konto im
  Exchange die **Impersonierung** (`zugriff: "impersonation"`) oder Vollzugriff auf die Postfächer
  geben (`zugriff: "delegation"`).
- `email_domaine`: Damit wird aus dem AD-Anmeldenamen die Postfach-Adresse gebaut, wenn das AD
  keine E-Mail-Adresse liefert.
- `standard_postfach`: Wessen Mails gelesen werden, wenn niemand angemeldet ist (z. B. Kommandozeile).
- `zugang.json` steht in `.gitignore` — Passwörter gehören nie ins Repository.

### Welches Postfach gelesen wird

Das Plugin bestimmt das Postfach aus der Anmeldung, ein Vertauschen ist nicht möglich:

1. Mit AD-Anmeldung: die E-Mail-Adresse aus dem Active Directory.
2. Sonst: Anmeldename + `email_domaine`, z. B. `mmueller@firma.de`.
3. Ohne Anmeldung: `standard_postfach`.

Der Agent kann als Argumente nur `anzahl` (höchstens 25), `ungelesen` und `suchbegriff` übergeben —
niemand kann damit das Postfach eines anderen lesen.
