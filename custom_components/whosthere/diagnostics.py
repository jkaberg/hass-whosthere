"""The integration's "Download diagnostics": what a bug report needs.

Stream statistics, the last visits and the library state, per camera. Secrets
are redacted; the names in the last visits are kept, since they show what
recognition decided."""

from __future__ import annotations

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.core import HomeAssistant

from . import WhosThereConfigEntry
from .const import CONF_API_KEY, CONF_DB_HOST, CONF_DB_PASSWORD, CONF_DB_USER

REDACT = {CONF_API_KEY, CONF_DB_PASSWORD, CONF_DB_USER, CONF_DB_HOST}


async def async_get_config_entry_diagnostics(hass: HomeAssistant, entry: WhosThereConfigEntry) -> dict:
    rt = entry.runtime_data
    rec = rt.backend.recognizer
    g = rec.gallery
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
        "cameras": {
            sub_id: {
                "camera": entry.subentries[sub_id].title,
                "recognizing": engine.recognizing,
                **engine.diagnostics(),
            }
            for sub_id, engine in rt.engines.items()
        },
    }
