"""Lokal installierte Ollama-Modelle und was sie können (completion, tools, embedding, ...)."""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request

from . import config

logger = logging.getLogger(__name__)


def _ollama(path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    with urllib.request.urlopen(urllib.request.Request(config.OLLAMA_BASE_URL + path, data=data), timeout=5) as r:
        return json.load(r)


# Cache für /api/tags und /api/show: {Schlüssel: (monotonic-Zeitstempel, Antwort)}. Fehlschläge landen
# nie hier — sonst sähe der Router Minuten lang keine wiederkommenden Modelle.
_cache: dict[str, tuple[float, dict]] = {}


def _cache_schluessel(path: str, payload: dict | None) -> str:
    return path + (json.dumps(payload, sort_keys=True) if payload is not None else "")


def _ollama_cached(path: str, payload: dict | None = None) -> dict:
    sekunden = config.OLLAMA_CACHE_SECONDS
    key = _cache_schluessel(path, payload)
    if sekunden > 0:
        eintrag = _cache.get(key)
        if eintrag is not None and time.monotonic() - eintrag[0] < sekunden:
            return eintrag[1]
    antwort = _ollama(path, payload)  # Fehler werfen durch: wird nicht gecacht
    if sekunden > 0:
        _cache[key] = (time.monotonic(), antwort)
    return antwort


def reset_cache() -> None:
    """Leert den Cache (die Tests rufen das vor jedem Lauf auf, damit keine alten Antworten sichtbar sind)."""
    _cache.clear()


def _milliarden(wert: object) -> float | None:
    """Rechnet Ollamas Größenangabe in Milliarden Parameter um: "2.3B" -> 2.3, "277.45M" -> 0.27745,
    "1.2T" -> 1200.0. Unlesbar oder fehlt: None."""
    match = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*([bBmMtT])\s*", str(wert or ""))
    if not match:
        return None
    zahl = float(match.group(1).replace(",", "."))
    return zahl * {"b": 1.0, "m": 1e-3, "t": 1e3}[match.group(2).lower()]


def parameter_sizes() -> dict[str, float]:
    """{Modellname: Milliarden Parameter} laut details.parameter_size aus /api/tags, lokale und Cloud-Modelle.
    Modelle ohne lesbare Angabe fehlen. Ist Ollama nicht erreichbar: {}."""
    try:
        tags = _ollama_cached("/api/tags")
    except Exception:
        logger.warning("Ollama-Modelle konnten nicht abgefragt werden", exc_info=True)
        return {}
    sizes = {}
    for modell in tags.get("models", []):
        name = modell.get("name")
        groesse = _milliarden((modell.get("details") or {}).get("parameter_size"))
        if name and groesse is not None:
            sizes[name] = groesse
    return sizes


def _models(cloud: bool) -> dict[str, list[str]]:
    try:
        names = [m["name"] for m in _ollama_cached("/api/tags")["models"] if bool(m.get("remote_host")) == cloud]
    except Exception:
        logger.warning("Ollama-Modelle konnten nicht abgefragt werden", exc_info=True)
        return {}
    models = {}
    for name in names:
        try:
            models[name] = _ollama_cached("/api/show", {"model": name}).get("capabilities", ["completion"])
        except Exception as exc:  # z. B. ein Cloud-Modell, das es nicht mehr gibt (HTTP 410): nur dieses weglassen
            logger.warning("Ollama-Modell %s nicht abfragbar, wird nicht angeboten: %s", name, exc)
    return models


def local_models() -> dict[str, list[str]]:
    """{Modellname: Fähigkeiten} aller lokal installierten Modelle. Leer, wenn Ollama nicht erreichbar ist.

    Cloud-Modelle fehlen absichtlich, sie würden Daten an fremde Server schicken.
    """
    return _models(cloud=False)


def cloud_models() -> dict[str, list[str]]:
    """{Modellname: Fähigkeiten} der in Ollama eingetragenen Cloud-Modelle (laufen auf fremden Servern)."""
    return _models(cloud=True)


def with_capability(capability: str) -> list[str]:
    return sorted(name for name, capabilities in local_models().items() if capability in capabilities)
