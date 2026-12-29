"""The integration's "Download diagnostics": what a bug report needs.

Stream statistics, the last visits and the library state, per camera. Secrets
and the Immich user are redacted, and people are `person_1`, `person_2`, ...:
the file is meant for public issues."""

from __future__ import annotations

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.core import HomeAssistant

from . import WhosThereConfigEntry
from .const import CONF_API_KEY, CONF_DB_HOST, CONF_DB_PASSWORD, CONF_DB_USER, CONF_OWNER

REDACT = {CONF_API_KEY, CONF_DB_PASSWORD, CONF_DB_USER, CONF_DB_HOST, CONF_OWNER}


def _without_names(history: list[dict], aliases: dict[str, str]) -> list[dict]:
    """The visits with each name replaced; one person keeps one alias throughout."""
    return [
        {**v, "recognized": [aliases.setdefault(n, f"person_{len(aliases) + 1}") for n in v["recognized"]]}
        for v in history
    ]


async def async_get_config_entry_diagnostics(hass: HomeAssistant, entry: WhosThereConfigEntry) -> dict:
    rt = entry.runtime_data
    rec = rt.backend.recognizer
    g = rec.gallery
    aliases: dict[str, str] = {}
    cameras = {}
    for sub_id, engine in rt.engines.items():
        d = engine.diagnostics()
        cameras[sub_id] = {
            "camera": entry.subentries[sub_id].title,
            "recognizing": engine.recognizing,
            **d,
            "history": _without_names(d["history"], aliases),
        }
    return {
        "entry": async_redact_data({**entry.data, **entry.options}, REDACT),
        "library": {
            "status": rec.status,
            "people": g.person_count,
            "faces": g.face_count,
            "model": g.model_id,
            "synced_at": g.synced_at,
            "checked_at": rec.checked_at,
            "last_error": rec.last_error,
        },
        "cameras": cameras,
    }
