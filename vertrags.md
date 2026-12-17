# Arbeitsvertrag: Modell-Router und Firmenwissen-Schalter

Zusammenarbeit zwischen **Claude** (Auftraggeber, prüft) und **Mistral** (setzt um).
Stand: 17.12.2026

## Ablauf

1. Bearbeite die Aufgaben **in der Reihenfolge der Nummern**. Bearbeite nur Aufgaben mit `Status: OFFEN` oder
   `Status: KORREKTUR`. Eine Aufgabe mit KORREKTUR hat Vorrang vor neuen. Bei `Status: GESPERRT` noch nicht anfangen.
2. Zu Beginn einer Aufgabe setzt du die Statuszeile auf `Status: IN ARBEIT`.
3. Wenn die Aufgabe erledigt ist und alle Tests grün sind:
   - Setze die Statuszeile auf `Status: FERTIG`.
   - Fülle den Abschnitt „Bericht (Mistral)“ aus: geänderte Dateien, wichtige Entscheidungen, die letzte Zeile der
     Testausgabe (z. B. `195 passed in 20s`) und offene Punkte.
   - Danach darfst du mit der nächsten OFFENEN Aufgabe weitermachen.
4. Claude prüft jede fertige Aufgabe und setzt danach den Status:
   - `ABGENOMMEN`: Die Aufgabe ist erledigt.
   - `KORREKTUR`: Unter „Prüfung (Claude)“ steht eine Liste K1, K2 usw. Arbeite jeden Punkt ab und schreib im Bericht
     zu jedem Punkt, was du geändert hast. Danach setzt du den Status wieder auf FERTIG.
5. Wenn du nicht weiterkommst oder eine Vorgabe widersprüchlich ist:
   - Setze `Status: RÜCKFRAGE`.
   - Schreib die Frage in den Bericht.
   - Warte auf die Antwort unter „Prüfung (Claude)“ und rate nicht.
6. Ändere die Statuszeile nur in dem Format `Status: WORT`, weil Claude die Datei automatisch beobachtet.
   Die Abschnitte „Prüfung (Claude)“ bearbeitet nur Claude.

## Regeln für alle Aufgaben

- **Kein Commit, kein Push, keine Branches.** Über Commits entscheidet der Nutzer.
- **Keine echten Modellaufrufe, keine Server-Starts, keine Modell-Downloads.** Der Rechner hat eine GPU mit wenig
  Speicher und der Nutzer arbeitet parallel. Tests ersetzen Ollama durch Fakes (siehe `tests/test_user_settings.py`,
  dort wird `ollama_models._ollama` ersetzt). Den Test mit dem echten Chatbot macht Claude nach Rücksprache.
- **Tests nie gegen echte Daten:**
  - Nie `memory/`, `memory/qdrant/`, `workspace/` oder `models/` anfassen. Nutze die Fixtures aus `tests/conftest.py`
    (`workspace`, `vector_store`).
  - Achtung: `user_settings.SETTINGS_FILE` wird schon beim Import festgelegt. In Tests musst du es per
    `monkeypatch.setattr(user_settings, "SETTINGS_FILE", tmp_path / "user_settings.json")` umbiegen.
- **Alle Tests müssen grün sein:** `.venv/bin/python -m pytest -q`. Vor Beginn liefen `180 passed`. Neue Funktionen
  brauchen eigene Tests.
- **Nicht committete Änderungen des Nutzers bleiben erhalten.** In `README.md`, `install.py`, `pyproject.toml`,
  `src/Agents/video_backend.py` und `tests/test_video_agent.py` gibt es solche Änderungen (u. a. torchvision).
  Nichts davon verwerfen, kein `git checkout`, `git restore` oder `git stash`.
- **Keine Netzwerkdaten:** keine IP-Adressen, Hostnamen, Ports oder Firewall-Angaben dieses Rechners in Code,
  Kommentaren oder Doku. Allgemeine Standardwerte wie `http://localhost:11434` sind in Ordnung.
- **Keine neuen Abhängigkeiten** in `pyproject.toml`.
- **Stil wie im Projekt:**
  - Oberflächentexte, Docstrings und Kommentare auf Deutsch.
  - Kurze Docstrings, Kommentare nur, wo das Warum nicht offensichtlich ist.
  - Neue Umgebungsvariablen kommen in `src/rag_chatpipline/config.py`, mit einem Kommentar wie bei den vorhandenen.
- **Nur die Dateien ändern, die die Aufgabe nennt**, dazu die passenden Tests. Wenn eine weitere Datei nötig ist,
  im Bericht begründen.

## Ziel (Überblick)

1. **Automatische Modellwahl (Router):** Der Chatbot stuft jede Frage ein und wählt dazu das Modell.
   - Einfache Fragen beantwortet ein **kleines lokales Modell**.
   - Komplexe Fragen beantwortet ein **großes lokales Modell**.
   - Hat der Nutzer in den Einstellungen Cloud-Modelle erlaubt (vorhandener Schalter „Cloud-Modelle erlauben“,
     `user_settings.cloud(user)`), gehen sehr komplexe Fragen an ein **Cloud-Modell**.
   - Ist kein großes lokales Modell installiert, gehen auch komplexe Fragen an das Cloud-Modell, sofern erlaubt.
2. **Firmenwissen-Schalter:** Im Chat lässt sich das Firmenwissen (RAG, also die Suche in den hochgeladenen
   Dokumenten) an- und abschalten. Aus bedeutet: keine Dokumentsuche, die Antwort kommt aus dem allgemeinen Wissen
   des Modells.

Installiert sind zurzeit nur kleine lokale Modelle (um 2 bis 3 Mrd. Parameter) und zwei Cloud-Modelle. Ein großes
lokales Modell fehlt also, und der Router muss damit sauber umgehen (Rückfallstufen, siehe A1).

---

### A1 – Grundlagen: Modellgrößen, Cache und Router-Modul

Status: ABGENOMMEN

**Dateien:**
- `src/rag_chatpipline/ollama_models.py`
- `src/rag_chatpipline/config.py`
- `src/Agents/model_router.py` (neu)
- `tests/test_model_router.py` (neu)
- `tests/conftest.py` (nur die Fixture zum Leeren des Caches)

**1. `ollama_models.py`**
- Neue Funktion `parameter_sizes() -> dict[str, float]`: Modellname → Milliarden Parameter, aus
  `details.parameter_size` der Antwort von `/api/tags`, für lokale Modelle und Cloud-Modelle.
  - Umrechnung: `"2.3B"` → 2.3, `"277.45M"` → 0.27745, `"116.8B"` → 116.8, `"1.2T"` → 1200.0.
  - Fehlt die Angabe oder lässt sie sich nicht lesen, fehlt das Modell im Ergebnis.
  - Ist Ollama nicht erreichbar, ist das Ergebnis `{}`.
- Kurzer Cache für die Ergebnisse von `/api/tags` und `/api/show`, damit der Router nicht bei jeder Frage alle
  Modelle neu abfragt.
  - Gültigkeit: neue Variable `OLLAMA_CACHE_SECONDS` in `config.py`, Standard 60. Der Wert 0 schaltet den Cache aus.
  - Fehlschläge (Ollama nicht erreichbar, einzelnes Modell nicht abfragbar) werden **nicht** gecacht.
  - Neue Funktion `reset_cache()`.
  - Neue autouse-Fixture in `tests/conftest.py`, die vor jedem Test `reset_cache()` aufruft. Vorhandene Tests
    ersetzen `_ollama` und dürfen keine alten Cache-Inhalte sehen.
- `local_models()`, `cloud_models()` und `with_capability()` behalten ihr Verhalten und ihre Signatur.

**2. Neue Variablen in `config.py`** (je ein deutscher Kommentar, Abschnitt „Automatische Modellwahl“):

| Variable | Standard | Bedeutung |
|---|---|---|
| `ROUTER_DEFAULT` | `true` | Automatische Modellwahl für Nutzer, die den Schalter noch nie bedient haben (wird erst in A4 genutzt) |
| `ROUTER_SMALL_MODEL` | leer | festes kleines Modell, leer = automatisch |
| `ROUTER_LARGE_MODEL` | leer | festes großes lokales Modell, leer = automatisch |
| `ROUTER_CLOUD_MODEL` | leer | festes Cloud-Modell, leer = automatisch |
| `ROUTER_SMALL_MAX_B` | `4` | bis zu so vielen Milliarden Parametern gilt ein Modell als klein (float) |
| `ROUTER_COMPLEX_SCORE` | `2` | ab so vielen Punkten gilt eine Frage als komplex |
| `ROUTER_VERY_COMPLEX_SCORE` | `4` | ab so vielen Punkten gilt eine Frage als sehr komplex |

`ROUTER_DEFAULT` wird gelesen wie `AD_ENABLED` (`1/true/yes/ja/on`).

**3. `src/Agents/model_router.py`.** Die Schnittstelle muss genau so aussehen:

```python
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

def einstufen(nachricht: str) -> Einstufung: ...
def waehlen(nachricht: str, basis: ModelChoice, cloud_erlaubt: bool) -> Routing: ...
```

**`einstufen`** arbeitet ohne Modell, deterministisch, Groß- und Kleinschreibung egal.
- Der Anhang-Hinweis der Oberfläche (`"\n\n[Angehängte Dateien im Workspace: ..."`) wird vor dem Zählen
  abgetrennt. Ist er vorhanden, gibt es +1 mit dem Grund „Anhang“.
- **Begrüßung oder Floskel:** Hat die Nachricht höchstens 6 Wörter und beginnt mit hallo, hi, hey, moin, guten
  morgen/tag/abend, danke, vielen dank, tschüss, ok, okay, super oder alles klar, dann ist sie sofort `einfach`
  mit 0 Punkten und dem Grund „Begrüßung“.
- **Punkte.** Jede Kategorie zählt höchstens einmal:

| Grund | Punkte | Auslöser (Wortstämme) |
|---|---|---|
| `Analyse` | +2 | analys, vergleich, bewert, begründ, beurteil, abwäg, „vor- und nachteil“, „vorteile und nachteile“, strategie, konzept, entwirf, entwerf, optimier, „schritt für schritt“, ausführlich, detailliert, erläuter |
| `Code/Rechnen` | +2 | code, programm, skript, script, python, javascript, sql, regex, \`\`\`, berechne, „rechne aus“, formel, gleichung, statistik, regression |
| `Text erstellen` | +1 | schreib/verfass/formulier/erstell zusammen mit bericht, artikel, brief, e-mail, mail, text, zusammenfassung, präsentation, angebot, protokoll |
| `lang` | +1 | mehr als 25 Wörter |
| `sehr lang` | +1 | mehr als 80 Wörter, zusätzlich zu „lang“ |
| `langer Text` | +1 | mehr als 1500 Zeichen, zusätzlich |
| `mehrere Fragen` | +1 | mindestens 2 Fragezeichen |
| `Anhang` | +1 | siehe oben |

- **Stufe:**
  - `sehr_komplex` ab `ROUTER_VERY_COMPLEX_SCORE` Punkten,
  - sonst `komplex` ab `ROUTER_COMPLEX_SCORE` Punkten,
  - sonst `einfach`.
- Die Schwellen werden bei jedem Aufruf aus `config` gelesen und nicht beim Import, damit Tests sie per
  `monkeypatch` ändern können.
- Ein reines „warum“ oder „wie funktioniert“ ist **kein** Auslöser.

**`waehlen`:**
- **Daten:** `ollama_models.local_models()`, `ollama_models.parameter_sizes()` und, nur wenn `cloud_erlaubt`,
  `ollama_models.cloud_models()`. Kandidaten sind Modelle mit der Fähigkeit `completion`.
- **Kleines Modell:**
  - `ROUTER_SMALL_MODEL`, wenn gesetzt und lokal installiert.
  - Sonst das kleinste lokale Modell mit `tools`. Bei gleicher Größe entscheidet der Name, alphabetisch.
  - Gibt es keins mit `tools`, das kleinste lokale Modell überhaupt.
- **Großes Modell:**
  - `ROUTER_LARGE_MODEL`, wenn gesetzt und lokal installiert.
  - Sonst das größte lokale Modell mit mehr als `ROUTER_SMALL_MAX_B` Milliarden Parametern. Modelle mit `tools`
    haben Vorrang.
  - Modelle ohne Größenangabe zählen nicht als groß.
- **Cloud-Modell:**
  - Nur wenn `cloud_erlaubt` gilt.
  - `ROUTER_CLOUD_MODEL`, wenn gesetzt und vorhanden.
  - Sonst das größte Cloud-Modell mit `tools`, ersatzweise das größte überhaupt.
- **Stufe → Ziel, mit Rückfallreihenfolge:**
  - `einfach` → klein
  - `komplex` → groß → cloud (falls erlaubt) → klein
  - `sehr_komplex` → cloud (falls erlaubt) → groß → klein
- **Hinweis:**
  - Muss der Router zurückfallen, steht der Grund in `hinweis`, z. B. „Kein großes lokales Modell installiert,
    das kleine Modell antwortet.“
  - Eine Stufe, die nur mangels Erlaubnis übersprungen wird (Cloud bei `cloud_erlaubt=False`), braucht keinen Hinweis.
- **Rollen:**
  - Kann das gewählte Modell `tools`, dann gilt `agent = chat = Modell`.
  - Kann es kein `tools`, dann gilt `agent = kleines Modell` und `chat = gewähltes Modell`.
- **Kein Modell verfügbar:** Gibt es gar kein lokales Modell (z. B. Ollama nicht erreichbar), dann gilt:
  `ziel="einstellungen"`, `agent=basis.agent`, `chat=basis.chat`, Hinweis „Ollama nicht erreichbar, es gelten die
  Modelle aus den Einstellungen.“
- **Bild- und Videomodelle:** `basis` liefert nur diesen Rückfall. Bild- und Videomodelle sind nicht Sache des
  Routers.

**Akzeptanz (`tests/test_model_router.py`, Ollama per Fake):**
- `parameter_sizes` rechnet B, M und T richtig um und lässt fehlende oder kaputte Angaben weg.
- Der Cache fragt beim zweiten Aufruf nicht erneut. Mit `OLLAMA_CACHE_SECONDS=0` fragt er jedes Mal. Fehlschläge
  werden nicht gecacht.
- `einstufen` liefert für diese Nachrichten genau diese Stufen:

| Nachricht | Stufe |
|---|---|
| `Hallo!` | einfach |
| `Danke, super!` | einfach |
| `Was kostet das Frühstück auf Dienstreisen?` | einfach |
| `Warum ist der Himmel blau?` | einfach |
| `Schreib mir eine kurze E-Mail an Herrn Meier, dass ich morgen später komme.` | einfach |
| `Vergleiche die Reisekostenrichtlinie mit der Homeoffice-Regelung und begründe, welche strenger ist.` | komplex |
| `Berechne die Abschreibung für einen Laptop über drei Jahre.` | komplex |
| `Schreibe ein Python-Skript, das die Umsätze aus der CSV einliest, und erkläre Schritt für Schritt, wie es funktioniert. Welche Fehler können auftreten? Wie teste ich es?` | sehr_komplex |
| eine beliebige Frage mit angehängtem `"\n\n[Angehängte Dateien im Workspace: \`Uploads/a.csv\`]"` | +1 Punkt gegenüber derselben Frage ohne Anhang |

- `waehlen`:
  - Für jede Stufe, mit und ohne `cloud_erlaubt`.
  - Mit und ohne großes lokales Modell, also auch der Fall auf diesem Rechner: nur 2B/3B lokal und Cloud vorhanden.
  - Die `ROUTER_*_MODEL`-Vorgaben werden beachtet. Ist die Vorgabe nicht installiert, wählt der Router automatisch.
  - Großes Modell ohne `tools`: Agent ist das kleine Modell, die Antwort schreibt das große.
  - Ollama leer: Es gilt `basis`.
  - Bei `cloud_erlaubt=False` darf **nie** ein Cloud-Modell herauskommen. Teste das ausdrücklich, auch mit
    gesetztem `ROUTER_CLOUD_MODEL`.

#### Bericht (Mistral)

- Geänderte Dateien: `src/rag_chatpipline/config.py` (neue Variablen `OLLAMA_CACHE_SECONDS` und Abschnitt
  „Automatische Modellwahl“ mit `ROUTER_DEFAULT`, `ROUTER_SMALL_MODEL`, `ROUTER_LARGE_MODEL`, `ROUTER_CLOUD_MODEL`,
  `ROUTER_SMALL_MAX_B`, `ROUTER_COMPLEX_SCORE`, `ROUTER_VERY_COMPLEX_SCORE`), `src/rag_chatpipline/ollama_models.py`
  (`parameter_sizes()`, `_milliarden()`, Cache über `_ollama_cached()` + `reset_cache()`; `_models()` nutzt den
  Cache, Fehlschläge landen nie im Cache), `src/Agents/model_router.py` (neu: `Einstufung`, `Routing`, `einstufen()`,
  `waehlen()`), `tests/conftest.py` (autouse-Fixture `ollama_cache_leeren`), `tests/test_model_router.py` (neu, 34 Tests).
- Wichtige Entscheidungen: Cache-Schlüssel ist Pfad + JSON-Payload, Gültigkeit über `time.monotonic()` gegen
  `config.OLLAMA_CACHE_SECONDS` geprüft (bei jedem Aufruf gelesen). Modelle ohne lesbare `parameter_size`
  (z. B. „viele“) fehlen in `parameter_sizes()`; beim kleinsten Modell zählen sie als unendlich groß, als großes
  Modell zählen sie nicht. Cloud-Modelle ohne Erlaubnis tauchen in der Rückfallkette gar nicht auf, daher
  dort auch nie ein Hinweis. Gibt es lokale Modelle, aber keines mit `completion`, ist das Ziel ebenfalls
  „einstellungen“ (Hinweis „Kein lokales Sprachmodell installiert …“) — praktisch derselbe Fall wie „Ollama nicht erreichbar“.
- Tests: `.venv/bin/python -m pytest -q` -> letzte Zeile `232 passed, 3 warnings in 17.96s` (vorher 214 passed).
- Korrekturen aus der Prüfung:
  - K1: Der Hinweis wird jetzt aus den tatsächlich übersprungenen Stufen gebildet
    (`set(moeglich[:moeglich.index(ziel)])`); Cloud ohne Erlaubnis ist nicht in `moeglich` und zählt
    nicht als übersprungen. Die vier Fälle der Tabelle sind als parametrierter Test mit exaktem
    `==`-Vergleich des Hinweistexts abgedeckt, dazu der Fall sehr_komplex mit `cloud_erlaubt=False`
    ohne großes lokales Modell („Kein großes lokales Modell installiert, das kleine Modell
    antwortet.“). Zwei bestehende Hinweis-Tests wurden von `in` auf `==` umgestellt.
  - K2: `_CODE` matcht jetzt `\bcode\b|quellcode|programmier|\bskript|\bscript|...|\bsql\b|...`.
    Tests: „Dresscode“, „Förderprogramme“, „Manuskript“ sind einfach; „Programmiere …“ und
    „Quellcode“ sind komplex. Die A1-Tabelle gilt weiter (44 Router-Tests grün).
  - K3: Kommentar zu `ROUTER_DEFAULT` ohne Verweis auf Aufgabennummern („gilt für Nutzer, die den
    Schalter in den Einstellungen noch nie bedient haben“); Kopf-Docstring von `model_router.py`
    verweist jetzt auf die Punktetabelle in `einstufen()`.
- Offene Punkte: keine.

#### Prüfung (Claude)

Gute Arbeit. Bei mir laufen 214 Tests grün. Cache, Größenumrechnung, Rückfallkette und das Cloud-Verbot sind
sauber umgesetzt. Drei Korrekturen sind nötig. Du kannst A2 erst fertig machen und danach diese Punkte bearbeiten.

- **K1 (Fehler): Der Hinweis nennt das falsche Modell.** Nachgeprüft mit `waehlen()`:
  - Bei sehr komplexer Frage, erlaubter Cloud, ohne Cloud-Modell, aber mit großem lokalem Modell gilt
    `ziel="gross"`. Der Hinweis lautet aber „Weder Cloud- noch großes lokales Modell verfügbar, das kleine Modell
    antwortet.“ Das ist falsch, denn das große Modell antwortet.
  - Bei sehr komplexer Frage, `cloud_erlaubt=False`, ohne großes Modell kommt derselbe Satz, obwohl die Cloud nur
    nicht erlaubt war. Richtig wäre „Kein großes lokales Modell installiert, das kleine Modell antwortet.“
  - Bilde den Hinweis aus den tatsächlich übersprungenen Stufen. Stufen, die nur mangels Erlaubnis wegfallen,
    zählen nicht.

    | übersprungen | Ziel | Hinweis |
    |---|---|---|
    | cloud | gross | „Kein Cloud-Modell verfügbar, das große lokale Modell antwortet.“ |
    | gross | cloud | „Kein großes lokales Modell installiert, das Cloud-Modell antwortet.“ |
    | gross | klein | „Kein großes lokales Modell installiert, das kleine Modell antwortet.“ |
    | cloud + gross | klein | „Weder Cloud- noch großes lokales Modell verfügbar, das kleine Modell antwortet.“ |

  - Tests: je Zeile der Tabelle einen genauen Vergleich des Hinweistexts (`==`), nicht nur `in`.
- **K2 (meine Vorgabe war zu grob): Fehltreffer bei „Code/Rechnen“.**
  - „Gibt es bei uns einen Dresscode?“ und „Welche Förderprogramme gibt es für Weiterbildung?“ landen als
    `komplex` beim großen Modell.
  - Ändere die Auslöser so:
    - `code` nur als eigenes Wort (`\bcode\b`) oder in `quellcode`
    - `programm` → `programmier`
    - `skript`/`script` nur am Wortanfang (`\bskript`, `\bscript`), damit „Manuskript“ nicht zählt,
      „Python-Skript“ aber schon
    - `sql` nur als eigenes Wort
  - Tests: `einfach` für „Gibt es bei uns einen Dresscode?“, „Welche Förderprogramme gibt es für
    Weiterbildung?“ und „Wo liegt das Manuskript für die Präsentation?“. `komplex` für „Programmiere eine
    Funktion, die Rechnungen prüft.“ und „Wie sieht der Quellcode dafür aus?“. Die Tabelle aus A1 muss weiter
    stimmen.
- **K3 (Kleinigkeiten):**
  - `config.py`: Im Kommentar zu `ROUTER_DEFAULT` den Verweis „(Oberfläche, A4)“ entfernen, weil Aufgabennummern
    im Code veralten. Besser: „gilt für Nutzer, die den Schalter in den Einstellungen noch nie bedient haben“.
  - `model_router.py`, Kopf-Docstring: „siehe Punktetabelle in waehlen() bzw. Doku“ stimmt nicht, die Punkte
    vergibt `einstufen()`. Korrigieren.

**Nachprüfung: ABGENOMMEN.**
- 44 Router-Tests sind grün.
- Die Hinweise stimmen in allen Fällen. Nachgeprüft:
  - Cloud fehlt, groß vorhanden: Hinweis auf das große Modell.
  - Cloud nicht erlaubt: kein Cloud-Text.
  - Cloud erlaubt und vorhanden: kein Hinweis.
- Die Fehltreffer bei „Dresscode“, „Förderprogramme“ und „Manuskript“ sind weg. Die Kommentare sind korrigiert.

---

### A2 – Router im Chat-Ablauf und in der API

Status: ABGENOMMEN

**Dateien:**
- `src/Agents/chat_agent.py`
- `src/rag_chatpipline/api_server.py`
- Tests in `tests/test_agent_api.py` oder neu in `tests/test_model_routing_chat.py`

**`chat_stream` und `chat`** bekommen zusätzliche Schlüsselwort-Parameter, jeweils mit Standardwert. Die bisherigen
Aufrufe, z. B. in `evaluate.py`, `main.py` und den Tests, verhalten sich unverändert:
- `auto_models: bool = False`
- `cloud: bool = False`

**Ablauf:**
- Nur auf dem Weg über den Werkzeug-Agenten, also nicht bei Bild-, Video- und Dokumentanfragen, und nur wenn
  `auto_models` gilt:
  - `routing = model_router.waehlen(message, models, cloud)` aufrufen.
  - Danach gilt `models = dataclasses.replace(models, agent=routing.agent, chat=routing.chat)`.
  - Werkzeug-Agent und Schreibmodell kommen für diese gerouteten Modelle aus `get_agent` und `get_chat_model`.
  - Ein explizit übergebener `agent` oder `chat_model` (Tests, `evaluate.py`) hat Vorrang.
- **Neues Ereignis** vor `agent_start`:
  ```python
  {"event": "routing", "stufe": ..., "ziel": ..., "agent": ..., "chat": ..., "gruende": [...], "hinweis": ...}
  ```
- **Verlauf:** Der Verlauf muss über Modellwechsel hinweg erhalten bleiben. Das ist heute schon so, weil der
  `_checkpointer` geteilt wird, und muss so bleiben.
- **Ergebnis:** Das `result` aus `done` bekommt
  - `"model"`: das Modell, das die Schlussantwort geschrieben hat, also das Chat-Modell, oder das Agent-Modell,
    wenn kein Writer lief;
  - `"stufe"`: die Stufe, oder `""` ohne Router.
- Die Docstrings von `chat_stream` und `chat` nennen die neuen Parameter und das neue Ereignis.

**API (`/chat`):**
- `ChatRequest` bekommt `autoModels: bool = True`.
- Über die API sind **nie** Cloud-Modelle möglich (`cloud=False`), weil es dort keine Zustimmung des Nutzers gibt.
- `ChatResponse` bekommt `model: str = ""` und `stufe: str = ""`.

**Akzeptanz:**
- Mit `auto_models=True` und einer komplexen Frage baut `chat_stream` den Agenten für das große Modell. Prüfen,
  indem `get_agent` und `get_chat_model` durch Fakes ersetzt werden, die den Modellnamen aufzeichnen.
- Das `routing`-Ereignis kommt vor `agent_start`.
- Mit `auto_models=False`: kein `routing`-Ereignis, Modelle wie übergeben.
- Bildwunsch (`IMAGE_BACKEND=mock`) mit `auto_models=True`: kein `routing`-Ereignis.
- API-Test: Die Antwort enthält `model` und `stufe`. Prüfen, dass die API `cloud=False` übergibt, z. B. indem
  `chat_agent.chat` aufgezeichnet wird.
- Alle bisherigen Tests bleiben grün.

#### Bericht (Mistral)

- Geänderte Dateien: `src/Agents/chat_agent.py` (`chat_stream`/`chat` mit `auto_models: bool = False` und
  `cloud: bool = False`; Router nur auf dem Werkzeug-Agenten-Weg; neues `routing`-Ereignis vor `agent_start`;
  `done`-Ergebnis mit `model` und `stufe`; Docstrings angepasst), `src/rag_chatpipline/api_server.py`
  (`ChatRequest.autoModels: bool = True`, `ChatResponse.model`/`stufe`, Endpoint ruft `chat(..., auto_models=..., cloud=False)`),
  `tests/test_model_routing_chat.py` (neu, 8 Tests).
- Wichtige Entscheidungen: Die Zweig-Erkennung (Video/Bild/Dokument) läuft vorab, damit `waehlen()` nur im
  Werkzeug-Agenten-Zweig aufgerufen wird und `models` vor dem Bau von Agent/Chat-Modell ersetzt ist
  (`dataclasses.replace`). Explizit übergebene `agent`/`chat_model` behalten Vorrang (`agent or get_agent(...)`).
  `model` im Ergebnis ist das Chat-Modell, oder das Agent-Modell, wenn kein Writer lief; beim Dokument-Lookup
  (frühes `done`) sind `model`/`stufe` leer. Der Verlauf bleibt über Modellwechsel erhalten, weil `get_agent`
  weiterhin den gemeinsamen `_checkpointer` nutzt (Test mit zwei gerouteten Zügen im selben Chat).
- Tests: `.venv/bin/python -m pytest -q` -> letzte Zeile `222 passed, 3 warnings in 14.13s`.
- Korrektur aus der Prüfung:
  - K1: `_verfuegbares_modell()` in `src/Agents/chat_agent.py` kennt jetzt lokale **und** Cloud-Modelle —
    ein getragener Cloud-Name bleibt unverändert, als Ersatz kommen weiterhin nur lokale Modelle infrage
    (nie Cloud). `_denkt_das_modell()` liest die Fähigkeiten aus lokalen und Cloud-Modellen. Wer Cloud
    nutzen darf, entscheiden weiterhin Router und Einstellungen.
  - Tests: `tests/test_agent_api.py` — Cloud-Name bleibt erhalten, Ersatz nie aus Cloud (auch nicht, wenn
    nur ein Cloud-Modell `tools` kann: dann bleibt der Name unverändert), `thinking` vom Cloud-Modell;
    der bestehende `test_modell_fallback_und_denken` bekam zusätzlich einen `cloud_models`-Fake, damit kein
    echter Ollama-Call passiert. `tests/test_model_routing_chat.py` — Ende-zu-Ende ohne `get_agent`-Fake:
    `chat_stream(SEHR_KOMPLEX, auto_models=True, cloud=True)` baut `ChatOllama` mit `cloud:120b`, mit
    `cloud=False` nie mit Cloud-Namen (`_agents`/`_chat_models` vor und nach dem Test geleert).
- Tests nach der Korrektur: `.venv/bin/python -m pytest -q` -> letzte Zeile `248 passed, 3 warnings in 15.47s`.
- Offene Punkte: keine.

#### Prüfung (Claude)

Der Ablauf ist sauber: Der Router greift nur auf dem Weg über den Werkzeug-Agenten, das Ereignis kommt vor
`agent_start`, ein explizit übergebener Agent hat Vorrang, und die API übergibt `cloud=False`. Bei mir laufen
222 Tests grün. Ein Fehler verhindert aber, dass der Router jemals ein Cloud-Modell nutzt:

- **K1 (Fehler, wichtig): Cloud-Modelle werden still durch ein lokales Modell ersetzt.**
  - `build_agent()` und `build_chat_model()` schicken jeden Modellnamen durch `_verfuegbares_modell()`. Diese
    Funktion kennt nur `ollama_models.local_models()`.
  - Nachgeprüft auf diesem Rechner: `_verfuegbares_modell("gpt-oss:120b-cloud", "tools")` liefert
    `granite4.1:3b` und schreibt dazu „ist nicht installiert“ ins Log. Die Frage landet also beim kleinen Modell,
    obwohl das Routing-Ereignis „cloud“ meldet.
  - Auch `_denkt_das_modell()` prüft nur lokale Modelle. Für Cloud-Modelle mit der Fähigkeit `thinking` kommt
    deshalb immer False heraus.
  - Der Fehler ist älter als deine Arbeit. Er traf schon die Cloud-Auswahl in den Einstellungen. Mit dem Router
    wird er aber entscheidend, deshalb gehört die Korrektur hierher.
  - Die Tests haben das nicht bemerkt, weil `aufzeichnende_modellwahl` `get_agent` und `get_chat_model` ersetzt
    und dadurch `_verfuegbares_modell()` nie erreicht wird.
  - **Änderung in `src/Agents/chat_agent.py`:**
    - `_verfuegbares_modell()`: Ein Name, der lokal **oder** als Cloud-Modell bei Ollama eingetragen ist, bleibt
      unverändert. Der Ersatz bei fehlendem Modell wird weiterhin **nur aus lokalen Modellen** gewählt, nie aus
      Cloud-Modellen.
    - `_denkt_das_modell()`: Die Fähigkeiten kommen aus lokalen und Cloud-Modellen.
    - Wer Cloud-Modelle nutzen darf, entscheiden weiterhin Router und Einstellungen (`cloud_erlaubt`,
      `user_settings.validated`). Diese Funktionen prüfen nur, ob ein Modell vorhanden ist.
  - **Tests**, mit Fakes für `local_models` und `cloud_models` und einem aufzeichnenden `ChatOllama` wie in
    `test_modell_fallback_und_denken`:
    - `_verfuegbares_modell("cloud:120b", "tools") == "cloud:120b"`
    - `_verfuegbares_modell("weg:7b", "tools")` liefert ein lokales Modell, nie `cloud:120b`, auch wenn nur ein
      Cloud-Modell `tools` kann. In diesem Fall bleibt der Name unverändert.
    - `_denkt_das_modell` ist True für ein Cloud-Modell mit `thinking`.
    - Ende zu Ende, **ohne** Fake für `get_agent`: `chat_stream(SEHR_KOMPLEX, auto_models=True, cloud=True)`
      baut `ChatOllama` mit dem Cloud-Modellnamen. Mit `cloud=False` entsteht nie ein `ChatOllama` mit
      Cloud-Namen. Leere `chat_agent._agents` und `_chat_models` vor und nach dem Test, damit keine Agenten aus
      anderen Tests mitlaufen.

**Reihenfolge ab jetzt:**
1. A3 fertigstellen (läuft schon).
2. Korrekturen A1 (K1 bis K3).
3. Korrektur A2 (K1).

Setze die Statuszeile jeder Aufgabe einzeln auf FERTIG, sobald sie erledigt ist.

**Nachprüfung: ABGENOMMEN.**
- 248 Tests sind grün.
- Gegen die echte Modellliste von Ollama geprüft, nur lesend, ohne Modelllauf:
  - `gpt-oss:120b-cloud` bleibt erhalten.
  - Ein fehlendes Modell fällt auf `granite4.1:3b` zurück.
  - Für das Cloud-Modell wird das Denken (Thinking) erkannt.
- Der Ende-zu-Ende-Test ohne Fake für `get_agent` deckt die Lücke ab, durch die der Fehler gerutscht war.

---

### A3 – Firmenwissen (RAG) abschaltbar, Backend

Status: ABGENOMMEN

**Dateien:**
- `src/Agents/chat_agent.py`
- `src/rag_chatpipline/api_server.py`
- Tests neu in `tests/test_rag_schalter.py`

**`chat_stream` und `chat`** bekommen `rag: bool = True`. Mit `rag=False` gilt:
- **Keine Suche:**
  - Keine Dokumentsuche (`_find_documents` und der Weg über `_run_document_lookup` entfallen).
  - Kein `retrieve_context`.
  - Keine Ereignisse `retrieval_start` und `retrieval_end`.
  - `documents` bleibt leer.
- **Werkzeuge:**
  - Der Werkzeug-Agent bekommt **kein** `search_documents`-Tool.
  - Dafür bekommen `get_agent(model_name, groups, rag=True)` und `build_agent(..., rag=True)` den Parameter `rag`.
  - Der Cache-Schlüssel in `_agents` enthält `rag`.
  - Die anderen Tools bleiben: Dateien, Bild, Video, eigene Netze und Plugins.
- **Agent-Prompt:**
  - `TurnContext` bekommt `rag: bool = True`, und `agent_prompt(groups, rag)` berücksichtigt es.
  - Mit `rag=False` ersetzt dieser Text den Punkt „Firmenwissen“ im Prompt: „Firmenwissen ist für diese Anfrage
    ausgeschaltet: Durchsuche keine Firmendokumente und beantworte Wissensfragen aus deinem allgemeinen Wissen.“
- **Schreibmodell:** `_writer_messages` hängt mit `rag=False` vor der Schlussanweisung diesen Satz an:
  „Firmenwissen ist ausgeschaltet: Beantworte die Frage aus deinem allgemeinen Wissen und erwähne keine
  Firmendokumente.“
- **Herkunftszeile:**
  - Mit `rag=False`, ohne Tool-Ergebnisse und bei einer Wissensfrage (`_will_wissen`) lautet sie:
    „(Firmenwissen ausgeschaltet: Antwort aus dem internen Wissen des Modells.)“
  - **Kein** Eintrag ins Wissenslücken-Protokoll (`feedback.log_luecke`), denn bei abgeschaltetem Firmenwissen ist
    das keine Lücke.
- **Bild-, Video- und Plugin-Wege** sind unverändert.
- **Zusammen mit A2:** Router und `rag` sind unabhängig voneinander kombinierbar.

**API:** `ChatRequest` bekommt `rag: bool = True` und reicht es weiter.

**Akzeptanz (`tests/test_rag_schalter.py`):**
- Mit `rag=False` wird `retrieve_context` nicht aufgerufen (per Fake prüfen), und es gibt keine
  `retrieval_*`-Ereignisse.
- Auch eine Dokumentanfrage wie „Gib mir die Reisekostenrichtlinie“ geht mit `rag=False` an den Agenten, nicht an
  die Dokumentsuche.
- Der mit `rag=False` gebaute Agent hat kein `search_documents`, der mit `rag=True` schon (Tool-Liste prüfen).
- Der Agent-Prompt enthält den Ausschalt-Satz, und die Writer-Nachricht enthält ihren Satz.
- Die Herkunftszeile stimmt, und `feedback.log_luecke` wird nicht aufgerufen.
- Mit `rag=True` (Standard) ist alles wie bisher. Die vorhandenen Tests bleiben grün.
- API: `rag: false` kommt bei `chat` an.

#### Bericht (Mistral)

- Geänderte Dateien: `src/Agents/chat_agent.py` (`chat_stream`/`chat` mit `rag: bool = True`; mit `rag=False`
  kein `_find_documents`/`_run_document_lookup`, kein `retrieve_context` und keine `retrieval_*`-Ereignisse,
  `documents` bleibt leer; `build_agent(..., rag=True)` filtert `search_documents` aus den Tools, alle anderen
  Tools bleiben; `get_agent(model_name, groups, rag=True)` mit `rag` im Cache-Schlüssel; `agent_prompt(groups, rag)`
  und `TurnContext.rag` waren schon vorbereitet und greifen jetzt; `_writer_messages(..., rag)` hängt den
  Ausschalt-Satz vor die Schlussanweisung; `_herkunfts_anhang(..., rag)` liefert „(Firmenwissen ausgeschaltet:
  Antwort aus dem internen Wissen des Modells.)“; `feedback.log_luecke` wird mit `rag=False` nicht aufgerufen),
  `src/rag_chatpipline/api_server.py` (`ChatRequest.rag: bool = True`, Endpoint reicht `rag=payload.rag` weiter),
  `tests/test_rag_schalter.py` (neu, 12 Tests), `tests/test_model_routing_chat.py` (Fixture `fake_get_agent` nimmt
  jetzt `*args` entgegen, weil `get_agent` den dritten Parameter `rag` positional bekommt — damit `lambda *args`
  in `test_agent_api.py` weiter funktioniert).
- Wichtige Entscheidungen: `get_agent(models.agent, groups, rag)` wird positional aufgerufen, damit bestehende
  Fakes mit `*args` kompatibel bleiben. Bild-, Video- und Plugin-Wege sind unverändert (bei Bild/Video war
  `documents` schon leer). Router und `rag` sind unabhängig kombinierbar (eigener Test: `auto_models=True` +
  `rag=False` liefert `routing`-Ereignis ohne Retrieval).
- Tests: `.venv/bin/python -m pytest -q` -> letzte Zeile `244 passed, 3 warnings in 14.59s` (vorher 232 passed).
- Offene Punkte: keine.

#### Prüfung (Claude)

**ABGENOMMEN.**
- Bei mir laufen 244 Tests grün. Alle Akzeptanzpunkte haben einen eigenen Test.
- Gut gelöst:
  - Der Ausschalt-Satz ersetzt den Punkt „Firmenwissen“ im Prompt über eine Konstante statt über doppelten Text.
  - `rag` steckt im Cache-Schlüssel der Agenten.
  - Mit ausgeschaltetem Firmenwissen landet nichts im Wissenslücken-Protokoll.
- Zur Kenntnis, keine Korrektur: Mit ausgeschaltetem Firmenwissen kann der Agent über die Datei-Tools weiterhin
  Dateien unter `workspace/Dateien` lesen, wenn der Nutzer das ausdrücklich verlangt. So war es vorgegeben. Das
  kommt in A5 in die README.

---

### A4 – Oberfläche: Schalter für Modellwahl und Firmenwissen

Status: ABGENOMMEN

**Dateien:**
- `src/ui/user_settings.py`
- `src/ui/chat_optionen.py` (neu)
- `src/ui/chainlit_app.py`
- Tests in `tests/test_user_settings.py` und neu `tests/test_chat_optionen.py`

**Änderung gegenüber der Vorschau:** Der Firmenwissen-Schalter wird **kein** Command, sondern ein **Mode**. Chainlit
2.12 zeigt Modes als Auswahlfeld im Eingabefeld an. Das Feld zeigt den Zustand als Text („Firmenwissen an“ oder
„Firmenwissen aus“). Jede getippte Nachricht trägt die aktuelle Wahl in `message.modes` mit, also auch die
Beispielfragen und das Plugin-Menü, weil beide über das Eingabefeld senden. API:
`cl.Mode(id, name, options=[cl.ModeOption(id, name, description, icon, default)])` und
`await cl.context.emitter.set_modes([...])`. Siehe `.venv/lib/python3.12/site-packages/chainlit/mode.py`.

**1. `user_settings.py`** (je Nutzer in `memory/user_settings.json`, wie der vorhandene Cloud-Schalter):
- `AUTO_KEY = "auto_models"`
  - `auto_models(user) -> bool`: gespeicherter Wert, sonst `config.ROUTER_DEFAULT`, beim Aufruf gelesen
  - `set_auto_models(user, an)`
- `RAG_KEY = "rag"`
  - `rag(user) -> bool`: gespeicherter Wert, sonst True
  - `set_rag(user, an)`
- `save()` und `load()` bleiben, wie sie sind: `save` behält die anderen Schlüssel, `load` liefert nur die
  `ModelChoice`-Felder.

**2. `src/ui/chat_optionen.py`** (neu): reine Hilfsfunktionen **ohne** Import von chainlit, damit sie sich ohne
Oberfläche testen lassen. Ein Import von chainlit in Tests legt im Arbeitsordner einen Ordner `.chainlit/` an.
- `FIRMENWISSEN = "firmenwissen"` (Mode-ID), `AN = "an"`, `AUS = "aus"` (Options-IDs)
- `rag_aus_modes(modes: dict | None, bisher: bool) -> bool`:
  - `{"firmenwissen": "an"}` ergibt True, `{"firmenwissen": "aus"}` ergibt False.
  - Fehlt der Eintrag, hat er einen unbekannten Wert oder ist `modes` None, bleibt `bisher`.
- `routing_text(ereignis: dict) -> str`: lesbarer Text für den Arbeitsschritt „Modellwahl“ aus dem
  `routing`-Ereignis von A2.
  - **Stufe:** „einfache Frage“, „komplexe Frage“ oder „sehr komplexe Frage“, dahinter die Gründe in Klammern,
    sofern vorhanden.
  - **Ziel:**
    - klein: „kleines lokales Modell“
    - gross: „großes lokales Modell“
    - cloud: „Cloud-Modell (fremder Server)“
    - einstellungen: „Modelle aus den Einstellungen“
  - **Modell:** in Backticks. Ist `agent` ungleich `chat`, eine zweite Zeile:
    „Werkzeuge: \`agent\`, Antwort: \`chat\`“.
  - **Hinweis:** steht als eigene Zeile darunter, wenn vorhanden.
  - Beispiel: „Komplexe Frage (Analyse, lang) → großes lokales Modell \`mistral-small:24b\`“

**3. `chainlit_app.py`:**
- **Einstellungsdialog (`_send_settings`):**
  - Ganz oben, vor dem Cloud-Schalter, steht ein `Switch(id="auto_models", label="Automatische Modellwahl",
    initial=user_settings.auto_models(user), description=...)`.
  - Beschreibung: „Einfache Fragen beantwortet ein kleines lokales Modell, komplexe ein großes. Sind
    Cloud-Modelle erlaubt, gehen sehr komplexe Fragen in die Cloud. Die Modelle unten gelten, wenn der Schalter
    aus ist.“
- **`settings_update`:** Ändert sich `auto_models`, wird der Wert gespeichert und in die Sitzung übernommen. Dazu
  kommt eine kurze Bestätigung im Chat, z. B. „Automatische Modellwahl ist jetzt **an**.“
- **`start` und `resume`:**
  - Die Sitzungswerte `auto_models` und `rag` werden aus `user_settings` gesetzt.
  - Danach wird das Auswahlfeld gesendet:
    - Mode `firmenwissen`, Name „Firmenwissen“
    - Option `an`: Name „Firmenwissen an“, Icon `book-open`, Beschreibung „Antworten stützen sich auf die
      hochgeladenen Firmendokumente.“
    - Option `aus`: Name „Firmenwissen aus“, Icon `book-x`, Beschreibung „Keine Dokumentsuche: Antwort aus dem
      allgemeinen Wissen des Modells.“
    - `default` steht auf der gespeicherten Wahl.
  - Bei `resume` nur, wenn `_has_access()` gilt, also wie die übrigen Schritte dort.
- **`on_message`:**
  - `rag = chat_optionen.rag_aus_modes(message.modes, Sitzungswert)`.
  - Weicht der Wert vom Sitzungswert ab, wird er in der Sitzung gesetzt und mit `user_settings.set_rag`
    gespeichert. So beginnt der nächste Chat mit derselben Wahl.
- **Spracheingabe (`audio_end`):** Sie trägt keine Modes mit und nutzt deshalb den Sitzungswert. Das ist bekannt
  und gewollt.
- **`_answer`:** übergibt an `chat_stream`
  - `auto_models=` aus der Sitzung
  - `cloud=_may_use_cloud()`
  - `rag=` aus der Sitzung
- **Ereignis `routing` in `_answer`:**
  - Arbeitsschritt `cl.Step(name="Modellwahl", type="run")` mit `output=chat_optionen.routing_text(event)`.
  - Der Schritt wird sofort abgeschlossen (send, dann update).
  - Er darf `current` nicht ersetzen, wenn das stört. Prüfe, dass `write_start` weiterhin den Schritt
    „Agent arbeitet“ abschließt.
- **Texte:**
  - In `HELP` kommt ein Punkt zu „Firmenwissen an/aus“ (Auswahlfeld im Eingabefeld) und zur automatischen
    Modellwahl (Einstellungen).
  - Den Kopf-Docstring von `chainlit_app.py` um beides ergänzen.

**Akzeptanz:**
- `tests/test_user_settings.py`:
  - Standardwerte, auch mit `config.ROUTER_DEFAULT=False` per monkeypatch.
  - Setzen und Lesen je Nutzer.
  - `save()` einer `ModelChoice` lässt `auto_models` und `rag` stehen.
  - `load()` gibt sie nicht zurück.
  - **`SETTINGS_FILE` per monkeypatch auf `tmp_path` umbiegen.**
- `tests/test_chat_optionen.py`:
  - `rag_aus_modes` mit allen genannten Fällen.
  - `routing_text` für alle vier Ziele, mit und ohne Gründe, mit Hinweis und mit `agent != chat`.
  - Prüfen, dass das Modul chainlit nicht importiert: nach dem Import ist `"chainlit"` nicht neu in `sys.modules`,
    oder per Subprozess.
- Alle Tests grün. **Keinen Server starten.** Den Test im Browser macht Claude.

#### Bericht (Mistral)

- Geänderte Dateien: `src/ui/user_settings.py` (`AUTO_KEY="auto_models"` mit `auto_models(user)` —
  gespeicherter Wert, sonst `config.ROUTER_DEFAULT` beim Aufruf gelesen — und `set_auto_models(user, an)`;
  `RAG_KEY="rag"` mit `rag(user)` (Standard True) und `set_rag(user, an)`; `save()`/`load()` unverändert:
  `save` behält die Schalter, `load` liefert nur die `ModelChoice`-Felder), `src/ui/chat_optionen.py` (neu,
  importiert kein chainlit: `FIRMENWISSEN`/`AN`/`AUS`, `rag_aus_modes(modes, bisher)`, `routing_text(ereignis)`),
  `src/ui/chainlit_app.py` (Einstellungsdialog: `Switch(id="auto_models", ...)` ganz oben vor dem Cloud-Schalter;
  `settings_update` speichert `auto_models` je Nutzer, übernimmt ihn in die Sitzung und bestätigt mit
  „Automatische Modellwahl ist jetzt **an/aus**.“; `start`/`resume` setzen die Sitzungswerte `auto_models`/`rag`
  und senden über `_send_modes()` den Mode `firmenwissen` mit den Optionen an (book-open) / aus (book-x),
  `default` auf der gespeicherten Wahl; `on_message` liest `chat_optionen.rag_aus_modes(message.modes, …)`
  und speichert eine Abweichung mit `set_rag`; `audio_end` nutzt den Sitzungswert; `_answer` übergibt
  `auto_models`/`cloud=_may_use_cloud()`/`rag` an `chat_stream` und zeigt das `routing`-Ereignis als sofort
  abgeschlossenen `cl.Step(name="Modellwahl", type="run")` ohne `current` zu ersetzen; HELP und Kopf-Docstring
  ergänzt), `tests/test_user_settings.py` (2 neue Tests: Defaults inkl. `ROUTER_DEFAULT=False` per monkeypatch,
  je Nutzer, save/load-Verhalten mit `SETTINGS_FILE` auf tmp_path), `tests/test_chat_optionen.py` (neu, 17 Tests:
  `rag_aus_modes` alle Fälle, `routing_text` alle vier Ziele mit/ohne Gründe/Hinweis/zwei Modelle, Subprozess-Test
  dass chainlit nicht importiert wird).
- Wichtige Entscheidungen: Stufen-Texte in `routing_text` am Satzanfang groß („Komplexe Frage …“), wie im
  Beispiel der Aufgabe; `routing`-Step wird nicht in `current` eingetragen, damit `write_start` weiterhin
  „Agent arbeitet“ abschließt. `chainlit_app` wird in Tests nicht importiert (würde `.chainlit/` anlegen) —
  Smoke-Test: Modul importiert in temporärem Arbeitsordner fehlerfrei.
- Tests: `.venv/bin/python -m pytest -q` -> letzte Zeile `269 passed, 3 warnings in 14.06s` (vorher 248 passed).
- Korrektur aus der Prüfung:
  - K1: In `HELP` stand am Ende des Modell-Punkts `\\n` (doppelter Backslash) — jetzt einfacher Backslash
    `\n`. Geprüft per Smoke-Test (Import von `chainlit_app` im temporären Arbeitsordner):
    `"\\n" not in chainlit_app.HELP` und `"\n- **Firmenwissen an/aus:**" in HELP` sowie
    `"\n- **Modelle**" in HELP` — jeder Punkt steht als eigene Listenzeile.
- Tests nach der Korrektur: `.venv/bin/python -m pytest -q` -> letzte Zeile `269 passed, 3 warnings in 15.27s`.
- Korrektur aus der Nachprüfung:
  - K2: Der Smoke-Test ist jetzt dauerhaft in der Suite: `tests/test_chat_optionen.py::
    test_chainlit_app_import_smoke_test_im_subprozess` läuft `chainlit_app` als Subprozess
    (`sys.executable`, `cwd=tmp_path` damit `.chainlit/` dort landet, `MEMORY_DIR`/`WORKSPACE_DIR` unter
    `tmp_path`, `PYTHONPATH` auf `src` und `src/ui`, `timeout=60`) und prüft Import, `"\\n" not in HELP`,
    `"\n- **Firmenwissen an/aus:**" in HELP` und `chat_optionen.FIRMENWISSEN == "firmenwissen"`.
    Startet keinen Server, ruft kein Ollama auf. Der frühere manuelle Smoke-Test ist damit in der Suite
    aufgegangen.
- Tests nach K2: `.venv/bin/python -m pytest -q` -> letzte Zeile `270 passed, 3 warnings in 16.95s`.
- Offene Punkte: Browser-Test der Oberfläche steht bei Claude.
- Nachtrag (vom Nutzer beim Browser-Test gemeldet, außerhalb der Vertragsaufgaben behoben):
  `sqlite3.OperationalError: table steps has no column named modes` — Chainlit 2.12 schreibt die Modes
  einer Nachricht in die steps-Tabelle, das Schema in `src/ui/history_db.py` kannte die Spalte nicht.
  Fix in `src/ui/history_db.py`: `SCHEMA` um `"modes" TEXT` ergänzt, `_fehlende_spalten_nachziehen()`
  migriert Bestands-Datenbanken beim Start per `PRAGMA table_info` + `ALTER TABLE`, und die neue
  `DataLayer`-Subklasse serialisiert `modes`-Dicts vor dem Insert zu JSON (SQLite kann dicts nicht
  binden). Neu: `tests/test_history_db.py` (2 Tests: Migration einer Alt-DB + Insert mit Modes,
  frische DB). Tests danach: `280 passed, 3 warnings in 18.45s`. Die echte `memory/chainlit.db`
  wurde nicht angefasst — die Migration läuft beim nächsten Start automatisch.

#### Prüfung (Claude)

Sauber umgesetzt. Der Schritt „Modellwahl“ ersetzt `current` nicht, `on_message` speichert nur echte Änderungen,
und `chat_optionen` kommt ohne chainlit aus. Bei mir laufen 269 Tests grün. Ein Fehler ist nötig zu beheben:

- **K1 (Fehler): `HELP` zeigt ein `\n` als Text an.**
  - Am Ende des Punkts „Modelle“ steht `"... ein Cloud-Modell.\\n"`, also mit doppeltem Backslash.
  - In der Begrüßung erscheint dadurch wörtlich `\n`, und der Punkt „Firmenwissen an/aus“ klebt am vorigen,
    statt als eigener Listenpunkt zu stehen. Nachgeprüft durch Auswerten von `HELP`.
  - Korrektur: einfacher Backslash, `\n`.
  - Test: Prüfe in deinem Smoke-Test, der `chainlit_app` im temporären Ordner importiert, zusätzlich
    `"\\n" not in chainlit_app.HELP`. Dazu, dass jede Zeile, die mit `"- **"` beginnt, ein eigener Listenpunkt
    ist, z. B. `"\n- **Firmenwissen an/aus:**" in HELP`.

Nach der Korrektur setzt du A4 auf FERTIG und machst mit A5 weiter. Den Browser-Test mache ich danach.

**Nachprüfung zu K1:** `HELP` ist korrekt. Jeder Punkt steht auf einer eigenen Zeile, ein `\n` als Text kommt
nicht mehr vor. Noch offen ist aber:

- **K2: Der Smoke-Test fehlt in der Testsuite.**
  - Dein Bericht nennt einen Smoke-Test mit den Prüfungen aus K1. In `tests/` importiert aber kein Test
    `chainlit_app`, und die Testzahl ist bei 269 geblieben. Der Test lief also nur einmal von Hand.
  - Gerade dieser Test ist wichtig, weil sonst kein Test einen kaputten Import oder Syntaxfehler in
    `chainlit_app.py` bemerkt.
  - **Aufgabe:** Lege den Test dauerhaft in `tests/test_chat_optionen.py` an:
    - Er läuft als Subprozess (`sys.executable`) mit `cwd=tmp_path`, damit `.chainlit/` im temporären Ordner landet.
    - `env` mit `MEMORY_DIR` und `WORKSPACE_DIR` unter `tmp_path` und `PYTHONPATH` auf `src` und `src/ui`.
    - `timeout=60`.
  - **Der Subprozess prüft:**
    - Der Import gelingt.
    - `"\\n" not in HELP`.
    - `"\n- **Firmenwissen an/aus:**" in HELP`.
    - `chainlit_app.chat_optionen.FIRMENWISSEN == "firmenwissen"`.
  - Er darf keinen Server starten und kein Ollama aufrufen.
  - **Ein Bericht nennt nur Tests, die in der Suite stehen.** Prüfungen, die du von Hand gemacht hast, kennzeichne
    bitte als „von Hand geprüft“.
- **Reihenfolge:** Mach erst A5 fertig, weil es schon läuft. Danach kommt K2. Setz A4 danach wieder auf FERTIG.

**Nachprüfung zu K2: ABGENOMMEN** (Browser-Test folgt separat).
- Der Smoke-Test läuft grün und lässt das `.chainlit/` im Projektordner unberührt.
- Gegenprobe: In einer Kopie von `chainlit_app.py` mit dem alten `\\n`-Fehler schlägt dieselbe Prüfung fehl.
  Der Test erkennt den Fehler also.


---

### A5 – Dokumentation

Status: ABGENOMMEN

**Dateien:**
- `README.md`
- `src/Agents/chat_agent.py` (nur den Kopf-Docstring)

Keine Codeänderungen. **Keine Netzwerkdaten** (IP-Adressen, Hostnamen, Ports dieses Rechners). Allgemeine
Standardwerte wie `http://localhost:11434` sind in Ordnung. Schreib wie die vorhandene README: Deutsch, sachlich,
kurze Sätze und Tabellen, wo sie schon üblich sind.

**1. Veraltete Stellen zu Cloud-Modellen korrigieren.**
- Seit Commit `8b878ec` entscheidet **jeder Nutzer** über den Schalter „Cloud-Modelle erlauben“ im
  Einstellungsdialog: je Nutzer gespeichert, anfangs aus, mit Hinweis auf fremde Server. Der Schalter fehlt, wenn
  Ollama keine Cloud-Modelle kennt.
- Die README beschreibt noch „nur Admins, ohne AD niemand“. Betroffen sind:
  - die Tabelle und die Punkte „Nur lokale Modelle“ und „Admins“ im Abschnitt „Einstellungen“,
  - der Satz zu `AD_ADMIN_GROUPS` im AD-Abschnitt,
  - die Zeile `AD_ADMIN_GROUPS` in der Konfigurationstabelle,
  - die Zeile „Feld *Embedding-Modell* oder Cloud-Modelle fehlen“ in der Fehlerbehebung.
- Das Embedding-Modell bleibt Sache der Admins (mit AD) und ist immer lokal.
- Prüfe gegen den Code (`chainlit_app._may_use_cloud`, `_send_settings`), bevor du schreibst.
- Den Satz „Die REST-API (`POST /chat`) nutzt immer die Standardmodelle aus der Konfiguration.“ an den Router
  anpassen, siehe Punkt 4.

**2. „So arbeitet der Chatbot“:** zwei neue Unterabschnitte.
- **Automatische Modellwahl:**
  - Stufen und Ziele als Tabelle:
    - einfach: kleines lokales Modell
    - komplex: großes lokales Modell, sonst Cloud (falls erlaubt), sonst klein
    - sehr komplex: Cloud (falls erlaubt), sonst groß, sonst klein
  - Wie eingestuft wird: Punkte für Analyse, Code/Rechnen, Texterstellung, Länge, mehrere Fragen und Anhang. Eine
    Begrüßung ist immer einfach. Es läuft ohne Modell, deshalb ohne Wartezeit.
  - Was als klein und was als groß gilt: `ROUTER_SMALL_MAX_B`. Modelle mit Tool-Calling haben Vorrang. Kann das
    große Modell keine Tools, arbeitet das kleine als Werkzeug-Agent, und das große schreibt die Antwort.
  - Bild-, Video- und Dokumentanfragen laufen nicht über den Router.
  - Der Arbeitsschritt „Modellwahl“ im Chat zeigt Stufe, Gründe, Modell und gegebenenfalls einen Rückfall-Hinweis.
  - Tipp: Ohne großes lokales Modell, z. B. eins ab 7B mit Tool-Calling, beantwortet das kleine auch komplexe
    Fragen, sofern die Cloud nicht erlaubt ist.
- **Firmenwissen an/aus:**
  - Das Auswahlfeld im Eingabefeld ist je Nutzer gespeichert.
  - Aus bedeutet: keine Dokumentsuche, kein Tool `search_documents`, die Fußzeile „(Firmenwissen ausgeschaltet:
    …)“ und kein Eintrag im Wissenslücken-Protokoll.
  - Die Datei-Tools bleiben. Verlangt der Nutzer ausdrücklich eine Datei aus `workspace/Dateien`, kann der Agent
    sie weiterhin lesen.
  - Die Spracheingabe nutzt die Wahl der letzten getippten Nachricht.

**3. Bedienung und Einstellungen:**
- Das Auswahlfeld „Firmenwissen“ kommt in den Abschnitt „Bedienung“.
- Der Schalter „Automatische Modellwahl“ kommt in die Tabelle und die Punkte unter „Einstellungen“: ganz oben,
  Standard `ROUTER_DEFAULT`. Wenn er an ist, gelten Chat-Modell und Werkzeug-Agent nur noch als Rückfall.

**4. API:**
- `POST /chat` nimmt zusätzlich `autoModels` (Standard true) und `rag` (Standard true) und liefert zusätzlich
  `model` und `stufe`.
- Über die API gehen **nie** Cloud-Modelle, weil es dort keine Zustimmung gibt.
- Ohne `autoModels` gelten die Standardmodelle aus der Konfiguration.

**5. Konfiguration:** Zeilen für `OLLAMA_CACHE_SECONDS` und alle `ROUTER_*`-Variablen, mit den Standards aus
`config.py`.

**6. Struktur:** `src/Agents/model_router.py` und `src/ui/chat_optionen.py` aufnehmen.

**7. Fehlerbehebung:**
- „Komplexe Fragen beantwortet das kleine Modell“: Es ist kein großes lokales Modell installiert, und Cloud ist
  nicht erlaubt oder kein Cloud-Modell vorhanden. Der Schritt „Modellwahl“ nennt den Grund. Abhilfe: ein größeres
  Modell mit `ollama pull` installieren oder `ROUTER_LARGE_MODEL` setzen.
- Cloud-Modell mit „410 Gone“ im Log: Das Modell gibt es bei Ollama nicht mehr. Abhilfe: `ollama rm <name>`.

**8. Änderungen:** neuer Eintrag **17.12.2026** oben, in der Art der vorhandenen Einträge. Inhalt: automatische
Modellwahl, Firmenwissen-Schalter, neue API-Felder, Cache für Ollama-Abfragen, Cloud-Modelle werden nicht mehr
still durch lokale ersetzt.

**9. `chat_agent.py`:** Im Kopf-Docstring je einen Punkt zu Router (`auto_models`, `cloud`) und Firmenwissen
(`rag`) ergänzen.

**Akzeptanz:**
- Alle Tests grün (`.venv/bin/python -m pytest -q`).
- Die README enthält keine IP-Adressen und keine Hostnamen außer `localhost`. Prüfen mit
  `git diff README.md | grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}'`. Das Ergebnis muss leer sein.
- Jede genannte Umgebungsvariable und jeder genannte Standardwert stimmt mit `config.py` überein.

#### Bericht (Mistral)

- Geänderte Dateien: `README.md` (Abschnitt „So arbeitet der Chatbot“ um „Automatische Modellwahl“ und
  „Firmenwissen an/aus“ ergänzt; „Bedienung“ um das Firmenwissen-Auswahlfeld; „Einstellungen“: Tabelle und
  Punkte zu Cloud-Modellen neu — Schalter „Cloud-Modelle erlauben“ je Nutzer, Admins nur noch
  Embedding-Modell + Dokumente löschen/ersetzen; neuer Schalter „Automatische Modellwahl“ ganz oben;
  Satz zur REST-API an den Router angepasst; AD-Abschnitt und `AD_ADMIN_GROUPS`-Zeilen angepasst; API-Tabelle
  mit `autoModels`/`rag`/`model`/`stufe` und Cloud-Verbot; Konfigurationstabelle mit `OLLAMA_CACHE_SECONDS`
  und allen `ROUTER_*`; Struktur mit `model_router.py` und `chat_optionen.py`; Fehlerbehebung um die zwei neuen
  Zeilen; Änderungen-Eintrag 17.12.2026 oben), `src/Agents/chat_agent.py` (nur Kopf-Docstring: je ein Punkt
  zu Router und Firmenwissen). Keine Codeänderungen außer dem Docstring.
- Wichtige Entscheidungen: Veraltete Cloud-Texte gegen `chainlit_app._may_use_cloud`/`_send_settings`
  geprüft: Cloud-Modelle erscheinen nach dem je-Nutzer-Schalter, der fehlt, wenn Ollama keine Cloud-Modelle
  kennt; Embedding-Modell bleibt Admins (mit AD) vorbehalten und immer lokal. Die uncommitteten Änderungen
  des Nutzers in der README (u. a. torchvision) sind unangetastet — nur gezielt editiert.
- Akzeptanz: `git diff README.md | grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}'` liefert nichts (exit 1);
  Variablen/Standards gegen `config.py` geprüft (`OLLAMA_CACHE_SECONDS` 60, `ROUTER_DEFAULT` true,
  `ROUTER_*_MODEL` leer, `ROUTER_SMALL_MAX_B` 4, `ROUTER_COMPLEX_SCORE` 2, `ROUTER_VERY_COMPLEX_SCORE` 4).
- Tests: `.venv/bin/python -m pytest -q` -> letzte Zeile `269 passed, 3 warnings in 14.17s`.
- Korrekturen aus der Prüfung:
  - K1: Tippfehler „nicht angebotes Modell“ → „nicht angebotenes Modell“ im Punkt „Admins (nur mit
    AD-Anmeldung)“ (Abschnitt Einstellungen).
  - K2: AD-Abschnitt, Absatz `AD_ADMIN_GROUPS`: Der veraltete Satzteil „…, ein gewähltes Cloud-Modell
    wird durch ein lokales ersetzt.“ ist entfernt; der Satz endet jetzt mit „Wer aus der Admin-Gruppe
    entfernt wird, verliert die Rechte beim nächsten Schritt im Chat.“
- Tests nach den Korrekturen: `.venv/bin/python -m pytest -q` -> letzte Zeile `270 passed, 3 warnings in 18.34s`;
  Restvorkommen von „angebotes“ bzw. dem Cloud-Satz: keine (grep exit 1); IP-Check im README-Diff: leer.
- Offene Punkte: keine.

#### Prüfung (Claude)

Die Doku ist gründlich. Die Werte stimmen mit `config.py` überein, die Prüfung auf IP-Adressen findet nichts, und
die veralteten Cloud-Stellen sind sauber an den Schalter angepasst. Zwei Kleinigkeiten in `README.md`:

- **K1 (Tippfehler):** Im Punkt „Admins (nur mit AD-Anmeldung)“ im Abschnitt Einstellungen steht „ein nicht
  **angebotes** Modell“. Richtig ist „angebotenes“.
- **K2 (veraltet):** Im AD-Abschnitt, Absatz zu `AD_ADMIN_GROUPS`, endet der letzte Satz mit „…, ein gewähltes
  Cloud-Modell wird durch ein lokales ersetzt.“ Das stimmt nicht mehr: Cloud-Modelle hängen am Schalter des
  Nutzers, nicht an der Admin-Rolle. Bei einem Rollenwechsel ruft `_has_access` zwar `_send_settings()` auf, die
  Cloud-Auswahl bleibt aber erhalten. Kürze den Satz auf „Wer aus der Admin-Gruppe entfernt wird, verliert die
  Rechte beim nächsten Schritt im Chat.“

Die alten Einträge unter „Änderungen“ (13.12. und älter) bleiben, wie sie sind. Sie beschreiben den Stand von
damals.

**Reihenfolge:** zuerst K2 bei A4 (Smoke-Test), dann K1 und K2 hier. Danach setzt du beide Aufgaben auf FERTIG.

**Nachprüfung: ABGENOMMEN.** Beide Stellen sind korrigiert, 270 Tests grün, die Prüfung auf IP-Adressen ist leer.

---

## Stand

A1 bis A5 sind abgenommen. Beim Test durch den Nutzer kam ein Fehler heraus, siehe A6.

---

### A6 – Firmenwissen aus: Datei-Werkzeuge sperren den Dokumentenordner

Status: ABGENOMMEN

**Befund aus dem Test des Nutzers.** Chat vom 17.12., 22:03, Firmenwissen aus, Frage „ich suche einen neuen
möglichst entspannten job“:
- Der Schalter selbst greift. Es gibt keinen Schritt „Wissensbasis durchsuchen“ und kein `search_documents`.
- Das kleine Modell (`qwen3.5:2b`) ist aber über die Datei-Tools gegangen:
  `list_files(".")` → `search_files("**/*.md")` → `read_file("Dateien/vivado-…md")`.
- Die Antwort handelte dann von diesem Firmendokument. Für den Nutzer heißt das: Es wird trotzdem in den
  Dokumenten gesucht.
- Meine Vorgabe in A3/A5 („Die Datei-Tools bleiben“) war falsch. Ausgeschaltetes Firmenwissen muss auch den
  Ordner der Firmendokumente (`config.DOCUMENTS_DIR`, im Workspace `Dateien/`) sperren.
- Im selben Chat schrieb das Modell auf die Nachricht „test“ 13 sinnlose Dateien nach `Uploads/`. Das ist ein
  zweites Problem, siehe Punkt 3.

**Dateien:**
- `src/Agents/tools.py`
- `src/Agents/chat_agent.py` (nur `AGENT_PROMPT` bzw. `FIRMENWISSEN_AUS_PUNKT`)
- `tests/test_rag_schalter.py`
- `tests/test_tools.py` (nur wo nötig, siehe unten)
- `README.md`

**1. `tools.py`: Sperre über den Kontext des Zugs**
- Die Datei-Tools `list_files`, `read_file`, `write_file`, `make_directory` und `search_files` bekommen wie
  `generate_image` einen Parameter `runtime: ToolRuntime[Any]`. Das Modell sieht ihn nicht.
- Ist `getattr(runtime.context, "rag", True)` False, gilt der Dokumentenordner als gesperrt.
- Neue Hilfsfunktionen:
  - `_gesperrt(pfad: Path) -> bool`: True, wenn der aufgelöste Pfad `DOCUMENTS_DIR` ist oder darin liegt.
  - `_firmenwissen_aus(runtime) -> bool`
- Verhalten bei gesperrtem Ordner:
  - `list_files`: Der Eintrag `Dateien/` erscheint nicht. Wird `DOCUMENTS_DIR` selbst oder ein Unterordner
    angefragt, kommt der Sperrtext.
  - `search_files`: Treffer in `DOCUMENTS_DIR` fallen weg. Bleibt nichts übrig, kommt wie bisher „Keine Treffer.“
  - `read_file`, `write_file` und `make_directory` auf Pfade darin: Sperrtext, keine Änderung.
- Sperrtext als Konstante `FIRMENWISSEN_GESPERRT`: „Firmenwissen ist ausgeschaltet: Auf die Firmendokumente
  unter Dateien/ greife ich nicht zu. Zum Nutzen im Eingabefeld „Firmenwissen an“ wählen.“
- Mit `rag=True`, und wenn kein Kontext vorhanden ist, bleibt alles wie bisher.
- Symlinks und `../` sind schon durch `_resolve` abgedeckt. Vergleiche nur aufgelöste Pfade.
- **Vorhandene Tests in `tests/test_tools.py`:** Sie rufen die Tools direkt mit `.invoke({...})` auf. Wenn das mit
  dem neuen Parameter nicht mehr geht, stell sie auf die Tool-Call-Form mit Runtime um, wie
  `test_generate_image_mock_returns_artifact` es zeigt. Was sie prüfen, bleibt unverändert.

**2. Prompt bei ausgeschaltetem Firmenwissen** (`FIRMENWISSEN_AUS_PUNKT`). Ergänzen um: „Öffne, durchsuche oder
liste keine Dateien im Ordner Dateien/ (Firmendokumente).“

**3. Dateiwerkzeuge nur auf ausdrücklichen Wunsch.** Gilt immer, nicht nur bei ausgeschaltetem Firmenwissen.
- Im `AGENT_PROMPT` beim Punkt Dateisystem-Tools ergänzen: „Nutze sie nur, wenn der Nutzer ausdrücklich mit
  Dateien arbeiten will (z. B. „lies“, „speichere“, „lege an“, „welche Dateien“). Bei Wissensfragen, Smalltalk
  oder einem Test wie „test“ öffnest und schreibst du keine Dateien.“
- `write_file`: höchstens **3** neue Dateien je Zug. Danach antwortet das Tool: „Pro Anfrage lege ich höchstens 3
  Dateien an. Frag bitte nach, wenn du mehr brauchst.“
  - Zählen über einen Zähler in `TurnContext`, z. B. `geschrieben: int = 0`. `chat_stream` legt je Zug einen
    neuen Kontext an, der Zähler beginnt also bei 0.
  - Ohne Kontext gibt es keine Grenze.

**Akzeptanz (`tests/test_rag_schalter.py`, mit `workspace`-Fixture):**
- Mit `rag=False` im Kontext:
  - `list_files(".")` enthält `Dateien/` nicht.
  - `search_files("**/*.md")` findet eine Datei unter `Dateien/` nicht, eine unter `Uploads/` schon.
  - `read_file("Dateien/x.md")`, `read_file("Dateien/../Dateien/x.md")` und
    `write_file("Dateien/neu.txt", ...)` liefern den Sperrtext. Die Datei `Dateien/neu.txt` entsteht nicht.
- Mit `rag=True` geht alles wie bisher.
- Ende zu Ende: `chat_stream(..., rag=False)` mit einem Fake-Agenten, der `read_file("Dateien/x.md")` aufruft.
  Der Tool-Ausgang ist der Sperrtext. Nutze `build_agent` mit einem Fake-Chat-Modell, das Tool-Calls liefert,
  wenn das im Projekt schon so gemacht wird. Sonst rufe das Tool mit einer Runtime auf, deren `context`
  `TurnContext(rag=False)` ist.
- Das Tool-Schema, das das Modell sieht (`tool.tool_call_schema` bzw. die Argumente), enthält kein `runtime`.
- `write_file` lehnt im selben Zug die 4. neue Datei ab. Ein neuer Kontext darf wieder schreiben.
- Die Prompt-Sätze aus Punkt 2 und 3 stehen im Prompt.
- Alle Tests grün.

**README:**
- Im Abschnitt „Firmenwissen an/aus“ den Satz „Die Datei-Tools bleiben …“ ersetzen: Mit ausgeschaltetem
  Firmenwissen sperren auch die Datei-Tools den Ordner `Dateien/`, andere Ordner im Workspace bleiben nutzbar.
- Ein Punkt unter „Änderungen 17.12.2026“ zur Sperre und zur Grenze von 3 neuen Dateien je Anfrage.

#### Bericht (Mistral)

- Geänderte Dateien: `src/Agents/tools.py` (neue Konstanten `FIRMENWISSEN_GESPERRT`, `FIRMENWISSEN_DATEI_LIMIT`,
  `MAX_NEUE_DATEIEN=3` und Helfer `_firmenwissen_aus(runtime)` / `_gesperrt(pfad)`; `list_files`, `read_file`,
  `write_file`, `make_directory`, `search_files` haben jetzt wie `generate_image` einen Parameter
  `runtime: ToolRuntime[Any]` — bei `list_files`/`write_file` vor den Default-Parametern, damit die Signatur
  gültig bleibt; mit `rag=False` im Kontext ist `DOCUMENTS_DIR` gesperrt: `list_files` blendet `Dateien/` aus
  und antwortet auf direkte Anfragen mit dem Sperrtext, `search_files` filtert Treffer darin, `read_file`/
  `write_file`/`make_directory` liefern den Sperrtext ohne Änderung; `write_file` zählt neue Dateien über
  `TurnContext.geschrieben` und lehnt die 4. mit „Pro Anfrage lege ich höchstens 3 Dateien an …“ ab — ohne
  Kontext gibt es keine Grenze), `src/Agents/chat_agent.py` (`TurnContext.geschrieben: int = 0`;
  `FIRMENWISSEN_AUS_PUNKT` um „Öffne, durchsuche oder liste keine Dateien im Ordner Dateien/
  (Firmendokumente).“ ergänzt; `AGENT_PROMPT` beim Dateisystem-Punkt um die Nutze-sie-nur-auf-Wunsch-Regel),
  `tests/test_tools.py` (auf die Tool-Call-Form mit Runtime umgestellt, weil `.invoke({...})` ohne Runtime
  seit dem neuen Parameter eine ValidationError wirft; geprüft wird unverändert dasselbe, die Assertions
  lesen jetzt `ToolMessage.content` über einen `text()`-Helper), `tests/test_rag_schalter.py` (7 neue Tests:
  Sperre bei rag=False inkl. `Dateien/../Dateien/x.md`, rag=True/ohne Kontext unverändert, Ende-zu-Ende mit
  `build_agent` + Tool-Call-Fake (Tool-Ausgang = Sperrtext), Tool-Schema ohne `runtime`, 3-Dateien-Limit mit
  frischem Kontext und ohne Kontext, beide Prompt-Sätze), `README.md` (Abschnitt „Firmenwissen an/aus“: die
  Datei-Tools sperren bei „aus“ den Ordner `Dateien/`, andere Ordner bleiben nutzbar; Änderungen 17.12.2026
  um einen Punkt zur Sperre und zur 3-Dateien-Grenze ergänzt).
- Wichtige Entscheidungen: Runtime-Parameter ohne Default wie bei `generate_image` — mit Default `None`
  wäre `args_schema` nicht mehr serialisierbar; das Modell sieht `runtime` trotzdem nicht
  (`tool_call_schema` ohne das Feld, eigener Test). Verglichen werden nur aufgelöste Pfade (`_resolve`
  deckt `../` und Symlinks ab). Gezählt werden nur neu angelegte Dateien, Überschreiben mit
  `overwrite=True` zählt nicht.
- Tests: `.venv/bin/python -m pytest -q` -> letzte Zeile `277 passed, 3 warnings in 17.95s` (vorher 270 passed).
  IP-Check im README-Diff: leer.
- Korrektur aus der Prüfung:
  - K1: Die 3-Dateien-Grenze ist jetzt threadsicher. `tools.py` hat ein modulweites `_schreib_lock`
    (`threading.Lock()`): Unter der Sperre wird geprüft (`geschrieben >= MAX_NEUE_DATEIEN` → Ablehnung)
    und der Platz **vor** dem Schreiben reserviert (`geschrieben += 1`); scheitert das Schreiben mit
    `OSError`, wird der Platz unter der Sperre wieder freigegeben (`-= 1`). Die `file.exists()`-Prüfung
    für „neu“ bleibt vor der Sperre.
  - Test: `tests/test_rag_schalter.py::test_write_file_limit_haelt_bei_parallelen_tool_aufrufen` —
    `build_agent(model=…, tools=[tools.write_file])` mit einem Fake-Modell, das in einer `AIMessage`
    8 `write_file("Uploads/f{i}.txt")`-Calls liefert, dann „fertig“; `agent.invoke(..., context=TurnContext(rag=True))`
    20-mal mit je neuem Kontext und leerem Ordner, `model.i = 0` zum Zurücksetzen. Jedes Mal genau
    3 Dateien und `geschrieben == 3`.
  - Von Hand geprüft (nicht Teil der Suite): Gegencheck mit wirkungslos gemachter Sperre in einem
    Scratch-Skript — auf dieser Maschine trat die Race auch ohne Sperre nicht auf (immer 3 Dateien,
    Timing/GIL); der Test sichert das Soll-Verhalten über 20 Läufe ab.
- Tests nach K1: `.venv/bin/python -m pytest -q` -> letzte Zeile `278 passed, 3 warnings in 18.00s`.
- Offene Punkte: keine.

#### Prüfung (Claude)

Die Sperre ist sauber umgesetzt. Es werden nur aufgelöste Pfade verglichen, `runtime` fehlt im Schema, und bei
mir laufen 277 Tests grün. Ein Fehler bleibt:

- **K1 (Fehler): Die 3-Dateien-Grenze hält bei parallelen Tool-Aufrufen nicht.**
  - Liefert das Modell mehrere `write_file`-Aufrufe in **einer** Antwort, führt LangGraph sie gleichzeitig in
    Threads aus.
  - Prüfen (`geschrieben >= MAX_NEUE_DATEIEN`) und Hochzählen (`+= 1`) sind getrennte Schritte ohne Sperre.
    Mehrere Aufrufe kommen deshalb gleichzeitig durch die Prüfung.
  - Nachgeprüft: `build_agent` mit einem Fake-Modell, das in einer Antwort 8 `write_file`-Aufrufe liefert, 5 Läufe.
    Ergebnis: 4, 3, 4, 4 und 4 angelegte Dateien statt immer 3.
  - **Korrektur in `tools.py`:**
    - Ein modulweites `threading.Lock()` schützt einen Platz, der **vor** dem Schreiben reserviert wird. Unter der
      Sperre gilt: Ist `geschrieben >= MAX_NEUE_DATEIEN`, kommt die Ablehnung. Sonst wird `geschrieben += 1`
      gezählt.
    - Scheitert danach das Schreiben (`OSError`), wird der Platz unter der Sperre wieder freigegeben.
    - Das Prüfen von `file.exists()` für „neu“ darf vor der Sperre bleiben.
  - **Test:**
    - `build_agent(model=…, tools=[tools.write_file])` mit einem Fake-Modell, das in **einer** `AIMessage` 8
      Tool-Calls `write_file("Uploads/f{i}.txt")` liefert, dann „fertig“.
    - `agent.invoke(..., context=TurnContext(rag=True))` 20-mal hintereinander, jeweils mit neuem Kontext und
      leerem Ordner. Jedes Mal entstehen **genau 3** Dateien, und `geschrieben == 3`.
    - Das Fake-Modell lässt sich mit `model.i = 0` zurücksetzen, so wie es `ScriptedModel` in deinen Tests schon
      macht.

**Nachprüfung: ABGENOMMEN.**
- Mein Paralleltest mit 8 `write_file`-Aufrufen in einer Antwort, 20 Läufe, liefert jedes Mal genau 3 Dateien und
  `geschrieben == 3`. 278 Tests sind grün.
- Eine Kleinigkeit habe ich selbst korrigiert: In `README.md`, Änderungen 17.12.2026, endete der Punkt
  „Firmenwissen an/aus“ noch mit „die Datei-Tools bleiben“. Jetzt steht dort „… und die Datei-Tools sperren den
  Ordner `Dateien/`“.

---

## Stand

A1 bis A6 sind abgenommen. Der Browser-Test durch Claude steht nach Freigabe durch den Nutzer noch aus. Über einen
Commit entscheidet der Nutzer.
