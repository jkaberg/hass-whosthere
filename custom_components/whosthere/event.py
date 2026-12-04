"""Event entity: one event per recognised name, and one per unknown visit."""

from __future__ import annotations

from homeassistant.components.event import EventEntity
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import WhosThereConfigEntry
from .const import EVENT_RECOGNIZED, EVENT_UNKNOWN
from .engine import Result
from .entity import WhosThereEntity, add_per_camera


async def async_setup_entry(
    hass: HomeAssistant, entry: WhosThereConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    add_per_camera(entry, add, lambda e: [FaceEvent(e, "face")])


class FaceEvent(WhosThereEntity, EventEntity):
    _attr_event_types = [EVENT_RECOGNIZED, EVENT_UNKNOWN]

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self.engine.on_result.append(self._on_result)
        self.async_on_remove(lambda: self.engine.on_result.remove(self._on_result))

    @callback
    def _on_result(self, result: Result) -> None:
        self._trigger_event(result.kind, result.attributes())
        self.async_write_ha_state()

    @callback
    def _handle_update(self) -> None:
        """Only real events change this entity."""
