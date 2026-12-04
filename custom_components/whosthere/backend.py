"""The recognition backend of a config entry: built from its type, kept fresh.

Backends are listed in `_FACTORIES`. Each returns a `Recognizer`; the rest of
the integration never sees which one it is.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta
import logging

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_time_interval

from .const import (
    BACKEND_IMMICH,
    CONF_ALBUM,
    CONF_API_KEY,
    CONF_API_URL,
    CONF_ARCHIVE,
    CONF_BACKEND,
    CONF_DB_HOST,
    CONF_DB_NAME,
    CONF_DB_PASSWORD,
    CONF_DB_PORT,
    CONF_DB_USER,
    CONF_DOOR,
    CONF_DOOR_FACES,
    CONF_DOOR_IMAGE,
    CONF_DOOR_KINDS,
    CONF_KEEP_DAYS,
    CONF_ML_URL,
    CONF_OWNER,
    CONF_PER_HOUR,
    DOMAIN,
    DOOR_DEFAULTS,
    DOOR_EXPIRE_HOURS,
    FACES_PER_PERSON,
    REFRESH_MINUTES,
    SIGNAL_GALLERY,
)
from .decision import Rules
from .door import DoorAlbum, DoorSettings
from .immich import ImmichML
from .immich_api import ImmichAPI
from .immich_db import ImmichDB, ImmichSchemaError
from .recognition import EmbeddingRecognizer, Recognizer

_LOGGER = logging.getLogger(__name__)

# Decided on the mean of a face's last 8 embeddings (single doorbell frames are
# too noisy: median 0.66-0.71 even for the right person). Cosine distance of
# that mean to the closest face of a person, and how far ahead of the next
# person it must be. Calibrated on 30 doorbell recordings against buffalo_l
# (tools/accuracy.py, docs/tuning.md): a wrong name never came closer than 0.615
# in a single frame or 0.634 as a mean; strangers stayed above 0.70.
IMMICH_RULES = Rules(
    max_distance=0.58, min_margin=0.12, min_frames=2, track_mean=True, track_window=8, unknown_distance=0.68
)


def _db(entry: ConfigEntry) -> ImmichDB:
    d = {**DOOR_DEFAULTS, **entry.data}
    return ImmichDB(
        d[CONF_DB_HOST],
        d[CONF_DB_PORT],
        d[CONF_DB_USER],
        d[CONF_DB_PASSWORD],
        d[CONF_DB_NAME],
        d[CONF_OWNER],
        FACES_PER_PERSON,
        door_faces_per_person=int(d[CONF_DOOR_FACES]),
    )


def door_settings(data: dict) -> DoorSettings:
    d = {**DOOR_DEFAULTS, **data}
    return DoorSettings(
        album=d[CONF_ALBUM],
        archive=bool(d[CONF_ARCHIVE]),
        kinds=d[CONF_DOOR_KINDS],
        image=d[CONF_DOOR_IMAGE],
        keep_days=int(d[CONF_KEEP_DAYS]),
        per_hour=int(d[CONF_PER_HOUR]),
    )


def _immich(hass: HomeAssistant, entry: ConfigEntry, on_change: Callable[[], None]) -> Recognizer:
    d = entry.data
    db = _db(entry)
    ml = ImmichML(async_get_clientsession(hass), d[CONF_ML_URL])
    return EmbeddingRecognizer(
        ml,
        db,
        hass.async_add_executor_job,
        hass.config.path(".storage", f"{DOMAIN}_gallery_{entry.entry_id}.npz"),
        hass.config.path(".storage", f"{DOMAIN}_warmup_{entry.entry_id}.jpg"),
        IMMICH_RULES,
        # one request at a time per camera: on CPU two slow each other down
        # (157 vs 231 ms each), and one named faces sooner (docs/latency.md)
        concurrency=1,
        on_change=on_change,
    )


_FACTORIES: dict[str, Callable[[HomeAssistant, ConfigEntry, Callable[[], None]], Recognizer]] = {
    BACKEND_IMMICH: _immich,
}

MODELS = {BACKEND_IMMICH: "Immich face library"}


class Backend:
    """One per config entry, shared by its cameras."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self.kind: str = entry.data.get(CONF_BACKEND, BACKEND_IMMICH)
        self.model = MODELS[self.kind]
        self.signal = SIGNAL_GALLERY.format(entry.entry_id)
        self.recognizer: Recognizer = _FACTORIES[self.kind](hass, entry, self._notify)
        self._unsub: Callable | None = None
        self._unsub_door: Callable | None = None
        self._tasks: set[asyncio.Task] = set()  # cancelled on stop
        self.door: DoorAlbum | None = None
        if self.kind == BACKEND_IMMICH and entry.data.get(CONF_DOOR):
            self.door = DoorAlbum(
                ImmichAPI(async_get_clientsession(hass), entry.data[CONF_API_URL], entry.data[CONF_API_KEY]),
                _db(entry),
                entry.entry_id,
                door_settings(entry.data),
                hass.async_add_executor_job,
                self._door_issue,
            )

    async def async_start(self) -> None:
        await self.recognizer.load()
        self._spawn(self.async_refresh(), "face library")
        self._unsub = async_track_time_interval(
            self.hass,
            self._tick_refresh,
            timedelta(minutes=REFRESH_MINUTES),
        )
        ir.async_delete_issue(self.hass, DOMAIN, f"door_auth_{self.entry.entry_id}")
        if self.door:
            door = self.door
            door.start(lambda coro: self._spawn(coro, "door album"))
            self._spawn(door.expire(), "door album expiry")
            self._unsub_door = async_track_time_interval(
                self.hass,
                self._tick_expire,
                timedelta(hours=DOOR_EXPIRE_HOURS),
            )

    # Timer actions must be callbacks: Home Assistant runs a plain function
    # (a lambda too) in a worker thread, where creating tasks is not safe.
    @callback
    def _tick_refresh(self, _now: datetime) -> None:
        self._spawn(self.async_refresh(), "refresh")

    @callback
    def _tick_expire(self, _now: datetime) -> None:
        if self.door:
            self._spawn(self.door.expire(), "door album expiry")

    def _spawn(self, coro, name: str) -> asyncio.Task:
        task = self.hass.async_create_background_task(coro, f"{DOMAIN} {name}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def stop(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._unsub:
            self._unsub()
            self._unsub = None
        if self._unsub_door:
            self._unsub_door()
            self._unsub_door = None
        if self.door:
            self.door.stop()

    async def async_refresh(self, force: bool = False) -> None:
        await self.recognizer.refresh(force)
        self._schema_issue()

    def _schema_issue(self) -> None:
        """A library query broken by an Immich upgrade is a repair, not a log line."""
        rec = self.recognizer
        issue = f"schema_{self.entry.entry_id}"
        if isinstance(rec.last_exception, ImmichSchemaError):
            ir.async_create_issue(
                self.hass,
                DOMAIN,
                issue,
                is_fixable=False,
                severity=ir.IssueSeverity.ERROR,
                translation_key="unsupported_schema",
                translation_placeholders={"error": rec.last_error or ""},
            )
        else:
            ir.async_delete_issue(self.hass, DOMAIN, issue)

    def _door_issue(self, error: str) -> None:
        """A refused API key pauses the door album until the entry is reconfigured."""
        ir.async_create_issue(
            self.hass,
            DOMAIN,
            f"door_auth_{self.entry.entry_id}",
            is_fixable=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key="door_auth",
            translation_placeholders={"error": error},
        )

    def _notify(self) -> None:
        async_dispatcher_send(self.hass, self.signal)
