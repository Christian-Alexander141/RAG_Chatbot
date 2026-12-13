"""Plugins als Werkzeuge der LangChain-Agenten. Anleitung: docs/plugins.md

Jedes Plugin liegt in einem eigenen Ordner unter PLUGINS_DIR (Standard: plugins/) und hat dort eine Datei
plugin.py. Darin steht eine Klasse, die von Plugin erbt. Beim ersten Aufbau eines Agenten werden alle diese
Klassen gefunden und als LangChain-Tools an create_agent(tools=...) übergeben. Das Sprachmodell liest
Name, Beschreibung und Parameter jedes Plugins und entscheidet selbst, wann es eines aufruft.

Plugins brauchen kein eigenes KI-Wissen: Der Agent (Sprachmodell) wählt das Plugin und übergibt die
Argumente, das Plugin selbst ist ganz normale Python-Logik, z. B. eine E-Mail als Entwurf speichern
oder einen Lead in einer Tabelle erfassen.

Ablauf eines Aufrufs: Sprachmodell -> Tool-Aufruf mit Argumenten -> Plugin.run(**Argumente)
-> Text (und optional ein Bild) -> zurück an das Sprachmodell, das daraus die Antwort schreibt.
"""
from __future__ import annotations

import importlib
import inspect
import json
import logging
import re
import shutil
import sys
import threading
import types
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.tools.base import create_schema_from_function

from rag_chatpipline import app_settings, config

logger = logging.getLogger(__name__)

NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
PLUGIN_FILE = "plugin.py"
_PACKAGE = "user_plugins"  # unter diesem Namen werden die Plugin-Ordner importiert
DISABLED_KEY = "disabled_plugins"  # Eintrag in memory/app_settings.json: Namen der abgeschalteten Plugins


@dataclass
class PluginResult:
    """Ergebnis mit Bild. Statt eines einfachen Textes kann run() auch das zurückgeben.

    text: geht an das Sprachmodell (wie ein normaler Rückgabetext)
    image: Bilddatei (PNG, JPG), die dem Nutzer im Chat angezeigt wird, z. B. ein Diagramm
    """

    text: str
    image: Optional[Path] = None


class Plugin:
    """Basisklasse für eigene Plugins. Pflicht sind name, description und run().

    Beispiel (plugins/email_entwurf/plugin.py):

        class EmailEntwurf(Plugin):
            name = "email_entwurf"
            description = "Speichert eine E-Mail als Entwurf im Workspace ab."

            def run(self, empfaenger: str, betreff: str) -> str:
                '''Args:
                    empfaenger: E-Mail-Adresse des Empfängers.
                    betreff: Betreffzeile der E-Mail.
                '''
                return f"Entwurf für {empfaenger} mit Betreff '{betreff}' angelegt."
    """

    #: Name des Tools, so ruft das Sprachmodell das Plugin auf. Nur a-z, 0-9 und _, z. B. "email_entwurf".
    name: str = ""
    #: Anzeige in der Oberfläche, z. B. "E-Mail-Entwurf". Leer = name.
    label: str = ""
    #: Beispielfragen, die der Chatstart als klickbare Chips anbietet, z. B. ("Fasse meine Mails zusammen",).
    #: Leer = dieses Plugin schlägt keine Beispiele vor.
    beispiele: Sequence[str] = ()
    #: Wofür das Plugin da ist und wann es genutzt werden soll. Das liest das Sprachmodell.
    description: str = ""
    #: Dateien im Plugin-Ordner, ohne die das Plugin nicht angeboten wird, z. B. ["config.json"].
    required_files: Sequence[str] = ()
    #: False = Plugin wird nicht angeboten. Abschalten im Code oder, ohne Codeänderung, in den
    #: Einstellungen der Oberfläche (dort können es Admins für alle Nutzer an- und abschalten).
    enabled: bool = True
    #: AD-Gruppen, deren Mitglieder das Plugin nutzen dürfen, z. B. ("HR", "Personal"). Leer = alle
    #: Nutzer. Ohne AD-Anmeldung gilt keine Einschränkung. Namen oder DNs, Groß-/Kleinschreibung egal.
    groups: Sequence[str] = ()

    #: Ordner des Plugins. Setzt der Lader, bevor setup() aufgerufen wird.
    folder: Path = Path(".")

    def setup(self) -> None:
        """Öffnet Verbindungen und lädt Dateien. Wird genau einmal aufgerufen, vor dem ersten run()."""

    def run(self, *args: Any, **kwargs: Any) -> Union[str, PluginResult]:
        """Führt das Plugin aus. Parameter mit Typangaben und Docstring (Abschnitt Args) werden zu den
        Tool-Argumenten. Rückgabe: Text für das Sprachmodell oder PluginResult (Text und Bild)."""
        raise NotImplementedError

    # === Hilfen für eigene Plugins ===
    def file(self, name: str) -> Path:
        """Pfad einer Datei im Plugin-Ordner, z. B. self.file("config.json")."""
        return self.folder / name

    @staticmethod
    def workspace_file(path: str) -> Path:
        """Datei aus dem Workspace, z. B. "Uploads/angebot.pdf". Pfade außerhalb des Workspace werden abgelehnt."""
        root = config.WORKSPACE_DIR.resolve()
        full = (root / path).resolve()
        if full != root and root not in full.parents:
            raise PermissionError(f"'{path}' liegt außerhalb des Workspace.")
        if not full.is_file():
            raise FileNotFoundError(f"'{path}' gibt es im Workspace nicht.")
        return full

    @staticmethod
    def workspace_dir(name: str) -> Path:
        """Ordner im Workspace (legt ihn an, falls fehlend), z. B. workspace_dir("Emails") für Entwürfe.
        Pfade außerhalb des Workspace werden abgelehnt."""
        if not name or Path(name).name != name:
            raise PermissionError(f"'{name}' ist kein einfacher Ordnername im Workspace.")
        directory = (config.WORKSPACE_DIR / name).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def new_image_path(self, suffix: str = ".png") -> Path:
        """Neuer Dateiname im Bilderordner, z. B. für ein Diagramm, das mit PluginResult angezeigt wird."""
        config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        return config.IMAGES_DIR / f"{datetime.now():%Y-%m-%d_%H-%M-%S-%f}_{self.name}{suffix}"

    # === intern ===
    _lock: threading.Lock
    _setup_done: bool = False

    def _prepare(self, folder: Path) -> None:
        self.folder = folder
        self.label = self.label or self.name
        self.description = self.description.strip() or inspect.getdoc(self.run) or ""
        self._lock = threading.Lock()
        self._setup_done = False

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r} aus {self.folder}>"


@dataclass
class PluginStatus:
    """Was beim Einlesen eines Plugin-Ordners herauskam (für Log und `python main.py --mode plugins`)."""

    folder: str
    name: str
    ready: bool
    message: str


# === Plugins finden ===
def _import_module(folder: Path) -> types.ModuleType:
    """Importiert plugin.py als Teil eines eigenen Pakets je Ordner.

    So funktionieren relative Importe ("from .helfer import etwas"), und zwei Plugins mit gleich
    benannten Hilfsdateien (z. B. beide mit hilfen.py) kommen sich nicht in die Quere.
    """
    if _PACKAGE not in sys.modules:
        root = types.ModuleType(_PACKAGE)
        root.__path__ = []
        sys.modules[_PACKAGE] = root
    package_name = _PACKAGE + "." + re.sub(r"\W", "_", folder.name)
    for key in [k for k in sys.modules if k == package_name or k.startswith(package_name + ".")]:
        del sys.modules[key]  # beim erneuten Einlesen den aktuellen Stand der Dateien nehmen
    package = types.ModuleType(package_name)
    package.__path__ = [str(folder)]
    sys.modules[package_name] = package
    return importlib.import_module(f"{package_name}.plugin")


def _plugin_classes(module: types.ModuleType) -> list[type[Plugin]]:
    return [
        obj for obj in vars(module).values()
        if inspect.isclass(obj) and issubclass(obj, Plugin) and obj is not Plugin
        and obj.__module__ == module.__name__
    ]


def _check(plugin: Plugin, taken: set[str]) -> Optional[str]:
    """Grund, warum das Plugin nicht angeboten wird, oder None."""
    if not NAME_PATTERN.match(plugin.name or ""):
        return f"name {plugin.name!r} ist ungültig: nur Kleinbuchstaben a-z, Ziffern und _, Beginn mit Buchstabe"
    if plugin.name in taken:
        return f"name {plugin.name!r} ist schon vergeben"
    if type(plugin).run is Plugin.run:
        return "run() fehlt"
    if not plugin.description:
        return "description fehlt (das Sprachmodell muss wissen, wofür das Plugin da ist)"
    if not plugin.enabled:
        return "ausgeschaltet (enabled = False)"
    missing = [f for f in plugin.required_files if not plugin.file(f).exists()]
    if missing:
        return f"Datei fehlt im Plugin-Ordner: {', '.join(missing)}"
    return None


def discover(directory: Optional[Path] = None, reserved: Sequence[str] = ()) -> tuple[list[Plugin], list[PluginStatus]]:
    """Liest alle Plugin-Ordner ein. Gibt die einsatzbereiten Plugins und den Status jedes Ordners zurück.

    Fehler in einem Plugin (Syntaxfehler, fehlende Pakete, fehlende Dateien) halten die App nicht auf,
    sie erscheinen nur im Status und im Log.
    """
    directory = directory or config.PLUGINS_DIR
    ready: list[Plugin] = []
    statuses: list[PluginStatus] = []
    taken = set(reserved)
    if not directory.is_dir():
        return ready, statuses
    for folder in sorted(p for p in directory.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        if not (folder / PLUGIN_FILE).is_file():
            continue
        try:
            module = _import_module(folder)
            classes = _plugin_classes(module)
        except Exception as exc:
            logger.warning("Plugin-Ordner %s konnte nicht geladen werden", folder, exc_info=True)
            statuses.append(PluginStatus(folder.name, "", False, f"{PLUGIN_FILE} fehlerhaft: {type(exc).__name__}: {exc}"))
            continue
        if not classes:
            statuses.append(PluginStatus(folder.name, "", False, f"keine Klasse, die von Plugin erbt, in {PLUGIN_FILE}"))
            continue
        for cls in classes:
            try:
                plugin = cls()
                plugin._prepare(folder)
            except Exception as exc:
                logger.warning("Plugin %s konnte nicht angelegt werden", cls.__name__, exc_info=True)
                statuses.append(PluginStatus(folder.name, "", False, f"{cls.__name__}(): {type(exc).__name__}: {exc}"))
                continue
            problem = _check(plugin, taken)
            message = problem or ("bereit" + (f", nur für Gruppen: {', '.join(plugin.groups)}" if plugin.groups else ""))
            statuses.append(PluginStatus(folder.name, plugin.name, problem is None, message))
            if problem is None:
                taken.add(plugin.name)
                ready.append(plugin)
    for status in statuses:
        log = logger.info if status.ready else logger.warning
        log("Plugin %s (%s): %s", status.name or "?", status.folder, status.message)
    return ready, statuses


# === Plugin als LangChain-Tool ===
def _publish_image(image: Path) -> str:
    """Legt ein Ergebnisbild in den Bilderordner (falls nötig) und gibt den Dateinamen zurück."""
    image = Path(image).resolve()
    images = config.IMAGES_DIR.resolve()
    if image.parent != images:
        images.mkdir(parents=True, exist_ok=True)
        target = images / f"{datetime.now():%Y-%m-%d_%H-%M-%S-%f}_{image.name}"
        shutil.copyfile(image, target)
        image = target
    return image.name


def run(plugin: Plugin, arguments: dict[str, Any]) -> tuple[str, dict]:
    """Ruft das Plugin auf wie ein Tool: richtet es beim ersten Mal ein, fängt Fehler ab.

    Gibt (Text für das Sprachmodell, Artefakt) zurück. Das Artefakt enthält ein Bild, falls das Plugin eins liefert.
    """
    try:
        with plugin._lock:  # ein Aufruf je Plugin gleichzeitig; setup() läuft nur einmal
            if not plugin._setup_done:
                logger.info("Richte Plugin %s ein", plugin.name)
                plugin.setup()
                plugin._setup_done = True
            result = plugin.run(**arguments)
    except Exception as exc:
        logger.warning("Plugin %s ist fehlgeschlagen", plugin.name, exc_info=True)
        return f"Das Plugin '{plugin.name}' ist fehlgeschlagen: {type(exc).__name__}: {exc}", {}
    if isinstance(result, PluginResult):
        if result.image is None:
            return result.text, {}
        return result.text, {"name": _publish_image(result.image), "plugin": plugin.name}
    return str(result), {}


def as_tool(plugin: Plugin) -> BaseTool:
    """Macht aus einem Plugin ein LangChain-Tool. Die Argumente kommen aus der Signatur von run()."""
    schema = create_schema_from_function(plugin.name, plugin.run, parse_docstring=True, error_on_invalid_docstring=False)

    def call(**arguments: Any) -> tuple[str, dict]:
        return run(plugin, arguments)

    return StructuredTool.from_function(
        func=call,
        name=plugin.name,
        description=plugin.description,
        args_schema=schema,
        response_format="content_and_artifact",
    )


# === An- und Abschalten (Einstellungen der Oberfläche) ===
def disabled_names() -> set[str]:
    """Namen der abgeschalteten Plugins. Gilt für alle Nutzer, gespeichert in memory/app_settings.json."""
    stored = app_settings.get(DISABLED_KEY) or []
    return {name for name in stored if isinstance(name, str)}


def set_enabled(name: str, enabled: bool) -> None:
    """Schaltet ein Plugin global an oder aus (Einstellungen der Oberfläche, gilt für alle Nutzer).

    Aufrufer prüfen selbst, ob der Nutzer das darf; der Name sollte einem einsatzbereiten Plugin
    gehören. Ungültige Einträge in der Datei ignoriert der Lader.
    """
    current = disabled_names()
    if enabled:
        current.discard(name)
    else:
        current.add(name)
    app_settings.put(DISABLED_KEY, sorted(current))
    reset()


# === Zwischenspeicher für die laufende App ===
# (alle gefundenen, aktiven, Statusmeldungen, aktive Tools je Name) — wird einmalig eingelesen
_cache: Optional[tuple[list[Plugin], list[Plugin], list[PluginStatus], dict[str, BaseTool]]] = None
_cache_lock = threading.Lock()


def _loaded() -> tuple[list[Plugin], list[Plugin], list[PluginStatus], dict[str, BaseTool]]:
    global _cache
    with _cache_lock:
        if _cache is None:
            from . import neural_networks  # Namen der eigenen Netze sind für Plugins tabu
            from .tools import TOOLS  # Namen der eingebauten Tools ebenso

            found, statuses = discover(reserved=[t.name for t in TOOLS + neural_networks.tools()])
            disabled = disabled_names()
            for status in statuses:
                if status.ready and status.name in disabled:
                    status.message = "in den Einstellungen deaktiviert (gilt für alle Nutzer)"
            active = [p for p in found if p.name not in disabled]
            _cache = (found, active, statuses, {p.name: as_tool(p) for p in active})
        return _cache


def _group_names(group: str) -> set[str]:
    """Gruppenname oder DN in allen Schreibweisen: der ganze Eintrag und, bei einem DN, dessen CN.

    So passt "HR" auf den DN "CN=HR,OU=Gruppen,DC=firma,DC=local" und umgekehrt.
    """
    names = {group.casefold()}
    if "=" in group:
        names.add(group.split(",")[0].split("=", 1)[1].casefold())
    return names


def _may_use(plugin: Plugin, user_groups: Optional[Sequence[str]]) -> bool:
    """Darf dieser Nutzer das Plugin nutzen? user_groups None = ohne AD: keine Einschränkung."""
    if not plugin.groups or user_groups is None:
        return True
    wanted: set[str] = set()
    for group in plugin.groups:
        wanted |= _group_names(group)
    return any(names & wanted for names in map(_group_names, user_groups))


def all_plugins() -> list[Plugin]:
    """Alle einsatzbereiten Plugins, auch die in den Einstellungen deaktivierten (z. B. für die Oberfläche)."""
    return list(_loaded()[0])


def plugins() -> list[Plugin]:
    """Aktive Plugins; in den Einstellungen deaktivierte fehlen hier."""
    return list(_loaded()[1])


def allowed(user_groups: Optional[Sequence[str]] = None) -> list[Plugin]:
    """Aktive Plugins, die dieser Nutzer nutzen darf (Plugin.groups, AD-Gruppen des Nutzers).

    user_groups None = ohne AD-Anmeldung: alle aktiven Plugins, auch die mit Gruppen-Einschränkung.
    """
    return [p for p in plugins() if _may_use(p, user_groups)]


def find(name: str) -> Optional[Plugin]:
    """Plugin nach Tool-Name suchen, auch wenn es deaktiviert ist (für --plugin und die Einstellungen)."""
    return next((p for p in _loaded()[0] if p.name == name), None)


def statuses() -> list[PluginStatus]:
    return list(_loaded()[2])


def tools(user_groups: Optional[Sequence[str]] = None) -> list[BaseTool]:
    """Aktive Plugins, die dieser Nutzer nutzen darf, als Tools, zum Anhängen an create_agent(tools=...)."""
    tool_map = _loaded()[3]
    return [tool_map[p.name] for p in allowed(user_groups)]


def labels() -> dict[str, str]:
    """{Tool-Name: Anzeigename} für die Arbeitsschritte und die Einstellungen. Auch deaktivierte."""
    return {p.name: p.label for p in _loaded()[0]}


def prompt_section(user_groups: Optional[Sequence[str]] = None) -> str:
    """Abschnitt für den System-Prompt des Werkzeug-Agenten. Kleine Modelle finden Tools so leichter."""
    found = allowed(user_groups)
    if not found:
        return ""
    lines = [f"- {p.name}: {p.description.splitlines()[0]}" for p in found]
    return (
        "- Plugins (als Tools): Rufe sie auf, wenn die Aufgabe zu ihrer Beschreibung passt, z. B. E-Mail-Entwürfe"
        " anlegen oder Leads im Vertrieb erfassen. Erfinde keine Ergebnisse und sag offen, wenn etwas nicht"
        " geklappt hat.\n"
        + "\n".join(f"  {line}" for line in lines)
    )


def reset() -> None:
    """Vergisst die eingelesenen Plugins. Beim nächsten Zugriff wird PLUGINS_DIR neu gelesen."""
    global _cache
    with _cache_lock:
        _cache = None


# === Kommandozeile: python main.py --mode plugins [--plugin NAME --args JSON] ===
def cli(name: Optional[str] = None, arguments: str = "{}") -> int:
    """Zeigt den Status aller Plugins. Mit name wird das Plugin direkt aufgerufen, ohne Sprachmodell."""
    print(f"Plugin-Ordner: {config.PLUGINS_DIR}")
    found = statuses()
    if not found:
        print("Keine Plugins gefunden. Je Plugin ein Unterordner mit plugin.py anlegen, siehe docs/plugins.md")
    for status in found:
        mark = "OK  " if status.ready else "--  "
        print(f"  {mark}{status.name or '?':28} {status.folder + '/':16} {status.message}")
    if not name:
        return 0 if all(s.ready for s in found) else 1

    plugin = find(name)
    if plugin is None:
        print(f"\nPlugin '{name}' ist nicht einsatzbereit oder unbekannt.")
        return 1
    tool = as_tool(plugin)
    print(f"\nTool, wie es das Sprachmodell sieht:\n  Name: {tool.name}\n  Beschreibung: {tool.description}")
    print(f"  Argumente: {json.dumps(tool.tool_call_schema.model_json_schema().get('properties', {}), ensure_ascii=False)}")
    try:
        parsed = json.loads(arguments)
        validated = tool.args_schema.model_validate(parsed).model_dump()
    except Exception as exc:
        print(f"\nUngültige Argumente {arguments}: {exc}")
        return 1
    text, artifact = run(plugin, validated)
    print(f"\nAufruf mit {validated}\nErgebnis:\n{text}")
    if artifact.get("name"):
        print(f"Bild: {config.IMAGES_DIR / artifact['name']}")
    return 0 if not text.startswith(f"Das Plugin '{plugin.name}' ist fehlgeschlagen") else 1
