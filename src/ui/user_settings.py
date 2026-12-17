"""Gewählte Modelle pro Nutzer, gespeichert in memory/user_settings.json."""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, fields

from Agents.models import ModelChoice
from rag_chatpipline import config

SETTINGS_FILE = config.MEMORY_DIR / "user_settings.json"
FIELDS = [f.name for f in fields(ModelChoice)]
CLOUD_KEY = "cloud_models"  # Schalter aus dem Einstellungsdialog: Cloud-Modelle erlauben (je Nutzer)
AUTO_KEY = "auto_models"  # Schalter aus dem Einstellungsdialog: automatische Modellwahl (Router), je Nutzer
RAG_KEY = "rag"  # Firmenwissen (Dokumentsuche) im Chat an/aus, je Nutzer
_lock = threading.Lock()


def _read_all() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_all(data: dict) -> None:
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load(user: str) -> dict[str, str]:
    saved = _read_all().get(user, {})
    return {k: v for k, v in saved.items() if k in FIELDS and isinstance(v, str)}


def save(user: str, choice: ModelChoice) -> None:
    with _lock:
        data = _read_all()
        data[user] = {**data.get(user, {}), **asdict(choice)}  # andere Einträge (z. B. der Cloud-Schalter) bleiben
        _write_all(data)


def cloud(user: str) -> bool:
    """Hat dieser Nutzer Cloud-Modelle in seinen Einstellungen aktiviert? Standard: aus — sie schicken
    Texte an fremde Server und erscheinen erst nach ausdrücklicher Zustimmung in den Auswahllisten."""
    return _read_all().get(user, {}).get(CLOUD_KEY) is True


def set_cloud(user: str, erlaubt: bool) -> None:
    with _lock:
        data = _read_all()
        data[user] = {**data.get(user, {}), CLOUD_KEY: bool(erlaubt)}
        _write_all(data)


def auto_models(user: str) -> bool:
    """Automatische Modellwahl (Router) für diesen Nutzer? Standard: ROUTER_DEFAULT — wird beim
    Aufruf gelesen, damit Tests den Standard per monkeypatch ändern können."""
    wert = _read_all().get(user, {}).get(AUTO_KEY)
    return wert if isinstance(wert, bool) else bool(config.ROUTER_DEFAULT)


def set_auto_models(user: str, an: bool) -> None:
    with _lock:
        data = _read_all()
        data[user] = {**data.get(user, {}), AUTO_KEY: bool(an)}
        _write_all(data)


def rag(user: str) -> bool:
    """Firmenwissen (Dokumentsuche in den hochgeladenen Dokumenten) für diesen Nutzer an? Standard: an."""
    return _read_all().get(user, {}).get(RAG_KEY) is not False


def set_rag(user: str, an: bool) -> None:
    with _lock:
        data = _read_all()
        data[user] = {**data.get(user, {}), RAG_KEY: bool(an)}
        _write_all(data)


def resolve(saved: dict[str, str], available: dict[str, list[str]]) -> ModelChoice:
    """Gespeicherte Wahl, sonst Standard. Ist ein Modell nicht mehr vorhanden, das erste verfügbare."""
    defaults = ModelChoice.defaults()
    values = {}
    for name in FIELDS:
        options = available.get(name) or []
        candidates = [saved.get(name), getattr(defaults, name)]
        values[name] = next((c for c in candidates if c and (not options or c in options)), options[0] if options else getattr(defaults, name))
    return ModelChoice(**values)


def validated(settings: dict, available: dict[str, list[str]], current: ModelChoice) -> ModelChoice:
    """Neue Wahl aus dem Dialog "Einstellungen". Die Werte kommen vom Browser und ließen sich fälschen: Was nicht
    angeboten wurde (z. B. ein Cloud-Modell für Nutzer ohne Admin-Rechte), bleibt bei der bisherigen Wahl."""
    values = {}
    for name in FIELDS:
        offered = available.get(name) or [getattr(current, name)]
        value = settings.get(name)
        values[name] = value if value in offered else getattr(current, name)
    return ModelChoice(**values)
