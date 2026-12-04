"""Sensors: who is in view, and the gallery state."""

from __future__ import annotations

from homeassistant.components.sensor import SensorEntity
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import dt as dt_util

from . import WhosThereConfigEntry
from .entity import LibraryEntity, WhosThereEntity, add_per_camera


async def async_setup_entry(
    hass: HomeAssistant, entry: WhosThereConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    add([GallerySensor(entry, entry.runtime_data.backend, "gallery")])
    add_per_camera(entry, add, lambda e: [PeopleSensor(e, "people")])


class PeopleSensor(WhosThereEntity, SensorEntity):
    """Who is in view right now: names from Immich, "Unknown" for a face that
    matches nobody, or "Nobody". Cleared when the visit ends. For automations
    use the attributes: `people` (names) and `unknown` (unnamed faces)."""

    @property
    def native_value(self) -> str:
        e = self.engine
        return ", ".join([*e.present, *["Unknown"] * min(e.unknown_in_view, 1)]) or "Nobody"

    @property
    def extra_state_attributes(self) -> dict:
        e = self.engine
        return {"people": list(e.present), "unknown": e.unknown_in_view}


class GallerySensor(LibraryEntity, SensorEntity):
    """Names known from the face library."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self) -> int:
        return self.backend.recognizer.gallery.person_count

    @property
    def extra_state_attributes(self) -> dict:
        r = self.backend.recognizer
        g = r.gallery
        return {
            "status": r.status,
            "faces": g.face_count,
            "names": g.names,
            "model": g.model_id,
            "updated_at": _iso(g.synced_at),
            "checked_at": _iso(r.checked_at),
            "last_error": r.last_error,
        }


def _iso(ts: float | None) -> str | None:
    return None if ts is None else dt_util.utc_from_timestamp(ts).isoformat()
