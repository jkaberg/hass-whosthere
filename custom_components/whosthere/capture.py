"""What to look at: frames from a camera entity.

`HACapture` reads the stream Home Assistant's camera entity offers (any
vendor whose integration provides a stream source: Reolink, UniFi Protect,
go2rtc, generic RTSP) and falls back to the entity's snapshots. A vendor
capture is only worth writing for a camera that pushes its own face crops.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Protocol

from homeassistant.components.camera import async_get_image, async_get_stream_source
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.event import async_call_later

from .const import DOMAIN
from .stream import Frame, FrameSource, StreamStats

_LOGGER = logging.getLogger(__name__)


class Capture(Protocol):
    """Per camera. Control calls are non-blocking; frames arrive through the
    on_frame callback given at construction (from any thread)."""

    stats: StreamStats

    def start(self) -> None: ...
    async def async_stop(self) -> None: ...
    def keep_connected(self, until: float) -> None: ...  # monotonic time
    def activate(self, until: float, fps: float) -> None: ...
    def deactivate(self) -> None: ...
    def set_cycle(self, seconds: float) -> None: ...  # consumer's time per frame
    async def snapshot(self) -> bytes | None: ...


class HACapture:
    """FrameSource on the camera entity's stream source, plus its snapshots."""

    def __init__(
        self,
        hass: HomeAssistant,
        camera: str,
        name: str,
        on_frame: Callable[[Frame], None],
        is_busy: Callable[[], bool],
        max_width: int,
    ) -> None:
        self.hass = hass
        self.camera = camera
        # no buffered-keyframe pre-roll: it is up to a GOP old and makes the
        # newest frame wait a backend cycle; replays showed it never helped
        self._source = FrameSource(name, on_frame, is_busy, max_width, preroll=False)
        self._tries = 0
        self._unsub: Callable | None = None
        self._stopped = False

    @property
    def stats(self) -> StreamStats:
        return self._source.stats

    def start(self) -> None:
        self._source.start()
        self.hass.async_create_background_task(self._resolve_url(), f"{DOMAIN} stream url")

    async def async_stop(self) -> None:
        self._stopped = True
        if self._unsub:
            self._unsub()
        self._source.stop()
        await self.hass.async_add_executor_job(self._source.join, 7.0)

    def keep_connected(self, until: float) -> None:
        self._source.keep_connected(until)

    def activate(self, until: float, fps: float) -> None:
        self._source.activate(until, fps)

    def deactivate(self) -> None:
        self._source.deactivate()

    def set_cycle(self, seconds: float) -> None:
        self._source.set_cycle(seconds)

    async def snapshot(self) -> bytes | None:
        try:
            return (await async_get_image(self.hass, self.camera, timeout=5)).content
        except HomeAssistantError:
            return None

    async def _resolve_url(self) -> None:
        try:
            url = await async_get_stream_source(self.hass, self.camera)
        except HomeAssistantError as e:
            # at startup the camera's integration usually comes up seconds later
            if self._tries >= 15:
                _LOGGER.warning("%s: no stream source yet (%s)", self.camera, e)
            url = None
        if self._stopped:
            return
        self._source.set_url(url)
        if url is None:
            self._tries += 1
            self._unsub = async_call_later(self.hass, 2 if self._tries < 15 else 30, self._retry)

    @callback
    def _retry(self, _now) -> None:
        self._unsub = None
        self.hass.async_create_background_task(self._resolve_url(), f"{DOMAIN} stream url")
