"""The last recognised (or unknown) face."""

from __future__ import annotations

from homeassistant.components.image import ImageEntity
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import WhosThereConfigEntry
from .const import BRAND_ICON_URL
from .entity import WhosThereEntity, add_per_camera


async def async_setup_entry(
    hass: HomeAssistant, entry: WhosThereConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    add_per_camera(entry, add, lambda e: [FaceImage(hass, e)])


class FaceImage(WhosThereEntity, ImageEntity):
    _attr_content_type = "image/jpeg"
    _brand_picture = False

    def __init__(self, hass: HomeAssistant, engine) -> None:
        WhosThereEntity.__init__(self, engine, "face_image")
        ImageEntity.__init__(self, hass)

    @property
    def entity_picture(self) -> str | None:
        """The logo until the first face, then the face itself."""
        return BRAND_ICON_URL if self.engine.last_image is None else super().entity_picture

    async def async_image(self) -> bytes | None:
        return self.engine.last_image

    @callback
    def _handle_update(self) -> None:
        if self.engine.last_image_at != self._attr_image_last_updated:
            self._attr_image_last_updated = self.engine.last_image_at
            self.async_write_ha_state()
