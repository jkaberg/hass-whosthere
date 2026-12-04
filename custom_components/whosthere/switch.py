"""Turn recognition on or off (kept across restarts)."""

from __future__ import annotations

from homeassistant.components.switch import SwitchEntity
from homeassistant.const import STATE_OFF, EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.restore_state import RestoreEntity

from . import WhosThereConfigEntry
from .entity import WhosThereEntity, add_per_camera


async def async_setup_entry(
    hass: HomeAssistant, entry: WhosThereConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    add_per_camera(entry, add, lambda e: [Enabled(e, "enabled")])


class Enabled(WhosThereEntity, SwitchEntity, RestoreEntity):
    _attr_entity_category = EntityCategory.CONFIG

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        if (last := await self.async_get_last_state()) is not None:
            self.engine.enabled = last.state != STATE_OFF

    @property
    def is_on(self) -> bool:
        return self.engine.enabled

    async def async_turn_on(self, **kwargs) -> None:
        self.engine.enabled = True
        self.async_write_ha_state()

    async def async_turn_off(self, **kwargs) -> None:
        self.engine.enabled = False
        self.async_write_ha_state()
