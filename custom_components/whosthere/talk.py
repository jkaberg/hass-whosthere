"""Play audio on a camera's speaker over its two-way audio channel.

ffmpeg turns the media into what the camera takes (G.711, phone quality), and
backchannel.py sends it to the camera over RTSP, on the stream address the
camera's own integration gives Home Assistant.

A doorbell buffers what it gets for a second or two before it plays it, and
drops that buffer when the talk session closes. Without silence at the end a
short greeting lost most of itself and came out as hiss (measured on a Reolink
doorbell: the last 0.9 s of every clip was gone), so each clip ends in PAD_S.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import contextlib
import logging

from homeassistant.components.camera import async_get_stream_source
from homeassistant.core import HomeAssistant
from yarl import URL

from .backchannel import CODECS, Backchannel, TalkError, Track

_LOGGER = logging.getLogger(__name__)

PAD_S = 2.5  # silence after a clip, so the camera plays what it has buffered
RENDER_TIMEOUT_S = 30  # text-to-speech is made while ffmpeg reads it
MAX_CLIP_S = 600
# What ffmpeg may open: the media, and whatever a playlist or redirect in it names.
PROTOCOLS = "http,https,tcp,tls"


def has_two_way_audio(hass: HomeAssistant, camera: str) -> bool:
    """Whether the camera's integration says the camera and its stream take
    audio back (Home Assistant 2026.11 and later; Reolink over RTSP)."""
    component = hass.data.get("camera")
    entity = component.get_entity(camera) if component is not None else None
    caps = getattr(entity, "camera_entity_capabilities", None)
    return bool(getattr(caps, "two_way_audio", False))


def is_web_url(url: str) -> bool:
    """http or https with a host: ffmpeg also opens files, devices and more."""
    try:
        u = URL(url)
    except ValueError:
        return False
    return u.scheme in ("http", "https") and bool(u.host)


async def render(hass: HomeAssistant, url: str, track: Track) -> bytes:
    """`url` as raw mono audio in the track's codec, with PAD_S of silence at the end."""
    if not is_web_url(url):
        raise TalkError("speaker_bad_url")
    binary = "ffmpeg"
    # the ffmpeg integration's binary when it is set up (its library may be missing)
    with contextlib.suppress(ImportError, ValueError):
        from homeassistant.components.ffmpeg import get_ffmpeg_manager

        binary = get_ffmpeg_manager(hass).binary
    args = [binary, "-hide_banner", "-v", "error", "-protocol_whitelist", PROTOCOLS, "-i", url, "-vn"]
    args += ["-af", f"apad=pad_dur={PAD_S}", "-ac", "1", "-ar", str(track.rate), "-f", CODECS[track.codec], "-"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
    except OSError as e:
        raise TalkError("speaker_failed", f"ffmpeg: {e}") from e
    try:
        out, err = await asyncio.wait_for(proc.communicate(), RENDER_TIMEOUT_S)
    except TimeoutError as e:
        raise TalkError("speaker_failed", "ffmpeg took too long to read the media") from e
    finally:
        if proc.returncode is None:  # too slow, or the clip was stopped
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
    if proc.returncode != 0 or not out:
        detail = err.decode(errors="replace").strip().splitlines()
        raise TalkError(
            "speaker_failed", f"ffmpeg could not read the media: {detail[-1] if detail else proc.returncode}"
        )
    if len(out) > MAX_CLIP_S * track.rate:  # one byte per sample
        raise TalkError("speaker_failed", "the media is too long for the speaker")
    return out


class Talkback:
    """One camera's speaker. `on_idle` is called whenever a clip has ended."""

    def __init__(self, hass: HomeAssistant, camera: str, on_idle: Callable[[], None]) -> None:
        self.hass = hass
        self.camera = camera
        self.on_idle = on_idle
        self._task: asyncio.Task | None = None

    async def play(self, url: str) -> bool:
        """Start playing `url` (http or https), and stop the clip still playing.
        Returns once the camera listens; False when a newer call took over first."""
        while self._task is not None:
            await self.stop()
        started: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._task = self.hass.async_create_background_task(self._run(url, started), f"{self.camera} speaker")
        return await started

    async def stop(self) -> None:
        """Hang up: the camera drops what it has not played yet."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run(self, url: str, started: asyncio.Future[bool]) -> None:
        session: Backchannel | None = None
        try:
            source = await async_get_stream_source(self.hass, self.camera)
            session = Backchannel(source or "")
            audio = await render(self.hass, url, await session.open())
            await session.play()
            if not started.done():
                started.set_result(True)
            await session.send(audio)
        except TalkError as e:
            if started.done():
                _LOGGER.warning("%s: the speaker stopped early: %s", self.camera, e)
            else:
                started.set_exception(e)
        except Exception as e:
            if started.done():
                raise
            started.set_exception(e)
        finally:
            if not started.done():
                started.set_result(False)
            try:
                if session is not None:
                    await session.close()
            finally:  # also when stopped while hanging up
                if self._task is asyncio.current_task():
                    self._task = None
                self.on_idle()
