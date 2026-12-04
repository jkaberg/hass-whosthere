"""Recognise now, and re-read the face library now."""

from __future__ import annotations

from homeassistant.components.button import ButtonEntity
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import WhosThereConfigEntry
from .entity import LibraryEntity, WhosThereEntity, add_per_camera


async def async_setup_entry(
    hass: HomeAssistant, entry: WhosThereConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    add([Refresh(entry, entry.runtime_data.backend, "refresh")])
    add_per_camera(entry, add, lambda e: [Recognize(e, "recognize")])


class Recognize(WhosThereEntity, ButtonEntity):
    async def async_press(self) -> None:
        self.engine.start_visit("button")


class Refresh(LibraryEntity, ButtonEntity):
    """Changes reach Home Assistant within minutes anyway; this is for the impatient."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC

    async def async_press(self) -> None:
        await self.backend.async_refresh(force=True)
