"""Base entities.

Camera entities attach to the camera's own device (a doorbell shows
"People in view" next to its other sensors). Library entities live on one
"Who's There" service device per backend entry.

On a camera's device our entities show the logo as their picture, so they
stand out from the camera's own rows. On our own devices the device page
already says whose they are, so they keep their icons.
"""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import callback
from homeassistant.helpers.device import async_entity_id_to_device
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity import Entity

from .backend import Backend
from .const import BRAND_ICON_URL, DOMAIN, SIGNAL_UPDATE
from .engine import Engine


class WhosThereEntity(Entity):
    """Belongs to the camera's device."""

    _attr_has_entity_name = True
    _attr_should_poll = False
    _brand_picture = True  # the image entity's picture is the face itself

    def __init__(self, engine: Engine, key: str) -> None:
        self.engine = engine
        self._attr_translation_key = key
        self._attr_unique_id = f"{engine.id}_{key}"
        if device := async_entity_id_to_device(engine.hass, engine.camera):
            self.device_entry = device  # shown on the camera's own device
            if self._brand_picture:
                self._attr_entity_picture = BRAND_ICON_URL
        else:  # camera without a device: give it one of ours
            self._attr_device_info = DeviceInfo(
                identifiers={(DOMAIN, engine.id)},
                name=engine.title,
                manufacturer="Who's There",
                model="Face recognition",
            )

    async def async_added_to_hass(self) -> None:
        for sig in (SIGNAL_UPDATE.format(self.engine.id), self.engine.backend.signal):
            self.async_on_remove(async_dispatcher_connect(self.hass, sig, self._handle_update))

    @callback
    def _handle_update(self) -> None:
        self.async_write_ha_state()


def add_per_camera(entry, add, factory) -> None:
    """Add each camera's entities to its subentry."""
    for engine in entry.runtime_data.engines.values():
        add(factory(engine), config_subentry_id=engine.id)


class LibraryEntity(Entity):
    """Belongs to the backend's Who's There device."""

    _attr_has_entity_name = True
    _attr_should_poll = False

    def __init__(self, entry: ConfigEntry, backend: Backend, key: str) -> None:
        self.backend = backend
        self._attr_translation_key = key
        self._attr_unique_id = f"{entry.entry_id}_{key}"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="Who's There",
            model=backend.model,
            entry_type=DeviceEntryType.SERVICE,
        )

    async def async_added_to_hass(self) -> None:
        self.async_on_remove(async_dispatcher_connect(self.hass, self.backend.signal, self.async_write_ha_state))
