"""Who's There: recognise faces at cameras against the people named in a face library.

A config entry is one face backend (library + face model); each camera is a
subentry of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

from homeassistant.components.http import StaticPathConfig
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.device import async_entity_id_to_device
from homeassistant.helpers.typing import ConfigType

from . import bench
from .backend import Backend
from .const import BRAND_ICON_PATH, CONF_CAMERA, DOMAIN, SUBENTRY_CAMERA
from .engine import Engine

_LOGGER = logging.getLogger(__name__)

PLATFORMS = [
    Platform.BINARY_SENSOR,
    Platform.BUTTON,
    Platform.EVENT,
    Platform.IMAGE,
    Platform.MEDIA_PLAYER,
    Platform.SENSOR,
    Platform.SWITCH,
]


@dataclass
class Runtime:
    backend: Backend
    engines: dict[str, Engine] = field(default_factory=dict)  # by subentry id


type WhosThereConfigEntry = ConfigEntry[Runtime]

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Serve the logo the camera-device entities show (once, not per entry).
    `http` is an after-dependency: a bare test harness may not load it."""
    if hass.http is not None:
        await hass.http.async_register_static_paths(
            [StaticPathConfig(BRAND_ICON_PATH, str(Path(__file__).parent / "brand" / "icon.png"))]
        )
    return True


async def async_setup_entry(hass: HomeAssistant, entry: WhosThereConfigEntry) -> bool:
    backend = Backend(hass, entry)
    await backend.async_start()
    rt = Runtime(backend)
    for sub in entry.subentries.values():
        if sub.subentry_type == SUBENTRY_CAMERA:
            rt.engines[sub.subentry_id] = Engine(hass, sub, backend)
            _drop_own_device(hass, entry, sub.subentry_id, sub.data[CONF_CAMERA])
    entry.runtime_data = rt
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    for engine in rt.engines.values():
        await engine.async_start()
    entry.async_on_unload(entry.add_update_listener(_reload))
    if _LOGGER.isEnabledFor(logging.DEBUG):  # a developer tool: not offered to everyone
        bench.async_register(hass)
    return True


async def async_migrate_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Version 1 entries (one per camera, Immich API key) cannot become a
    database connection by themselves."""
    if entry.version == 1:
        _LOGGER.error(
            "'%s' is from an older Who's There: delete it and add Who's There again "
            "(Immich database, then the cameras)",
            entry.title,
        )
        return False
    return True


async def async_unload_entry(hass: HomeAssistant, entry: WhosThereConfigEntry) -> bool:
    ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    rt = entry.runtime_data
    for engine in rt.engines.values():
        await engine.async_stop()
    rt.backend.stop()
    return ok


async def _reload(hass: HomeAssistant, entry: WhosThereConfigEntry) -> None:
    """Cameras added, changed or removed."""
    await hass.config_entries.async_reload(entry.entry_id)


def _drop_own_device(hass: HomeAssistant, entry: WhosThereConfigEntry, subentry_id: str, camera: str) -> None:
    """Entities sit on the camera's device when it has one: remove our stand-in."""
    if async_entity_id_to_device(hass, camera) is None:
        return
    reg = dr.async_get(hass)
    ident = (DOMAIN, subentry_id)
    if by_identifier := getattr(reg, "async_get_device_by_identifier", None):
        dev = by_identifier(ident, entry.entry_id)
    else:  # Home Assistant before the per-entry lookup
        dev = reg.async_get_device(identifiers={ident})
    if dev:
        reg.async_remove_device(dev.id)
