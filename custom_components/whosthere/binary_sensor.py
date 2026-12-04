"""On while a visit is being recognised.

Diagnostic: automations want the event entity or the people sensor. The stream
statistics and last visits a bug report needs are in the integration's
diagnostics download."""

from __future__ import annotations

from homeassistant.components.binary_sensor import BinarySensorEntity
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import WhosThereConfigEntry
from .entity import WhosThereEntity, add_per_camera


async def async_setup_entry(
    hass: HomeAssistant, entry: WhosThereConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    add_per_camera(entry, add, lambda e: [Recognizing(e, "recognizing")])


class Recognizing(WhosThereEntity, BinarySensorEntity):
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def is_on(self) -> bool:
        return self.engine.recognizing
