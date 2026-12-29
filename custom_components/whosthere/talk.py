"""Play audio on a camera's speaker over its two-way audio channel.

Home Assistant's two-way audio lets the browser talk through a camera: the
frontend sends its microphone over WebRTC to go2rtc, which forwards it on the
camera's RTSP backchannel. The speaker plays a file the same way, without a
browser: go2rtc's play call (`POST /api/streams?dst=<stream>&src=<file>`) has
ffmpeg read the file and sends it on the backchannel. `#audio=auto` lets go2rtc
pick a codec the camera takes (a Reolink doorbell wants PCMU at 8 kHz), and
`#input=file` reads it at its own pace, so a short clip is not sent at once.

A doorbell buffers what it gets for a second or two before it plays it, and
drops that buffer when the talk session closes. go2rtc closes it one second
after the file ends, so a short greeting lost most of itself and came out as
hiss (measured on a Reolink doorbell: the last 0.9 s of every clip was gone).
Each clip is therefore rendered here first, with silence added at the end, and
served to go2rtc from a short-lived URL. go2rtc refuses a source with spaces,
so it cannot be told to add the silence itself.

The speaker uses a go2rtc stream of its own. Home Assistant names its streams
after the camera entity and adds them only when someone opens the camera,
rewriting the source as it goes; sharing that name would fight over it.

The go2rtc server is one the user names in the camera's options (address, and a
login if it has one).
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Mapping
import contextlib
from dataclasses import dataclass, field
import logging
import secrets
import time

from aiohttp import ClientError, ClientTimeout, web
from homeassistant.components.camera import async_get_stream_source
from homeassistant.components.http import HomeAssistantView
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.network import NoURLAvailableError, get_url
from yarl import URL

from .const import CONF_GO2RTC_PASSWORD, CONF_GO2RTC_URL, CONF_GO2RTC_USER, DOMAIN

_LOGGER = logging.getLogger(__name__)

_TIMEOUT = ClientTimeout(total=15)  # a play call dials the camera first

PAD_S = 2.5  # silence after a clip, so the camera plays what it has buffered
RENDER_TIMEOUT_S = 30  # text-to-speech is made while ffmpeg reads it
MAX_CLIP_BYTES = 20 * 1024 * 1024  # about 10 minutes at 16 kHz
CLIP_TTL_S = 300
# What ffmpeg may open: the media, and whatever a playlist or redirect in it names.
PROTOCOLS = "http,https,tcp,tls"
CLIP_PATH = f"/api/{DOMAIN}/speaker/{{token}}.wav"
CLIPS = f"{DOMAIN}_speaker_clips"  # hass.data: token -> (wav, expires)


class TalkError(Exception):
    """The speaker could not play. `key` names the translated message."""

    def __init__(self, key: str, detail: str = "") -> None:
        super().__init__(detail or key)
        self.key = key
        self.detail = detail


@dataclass(frozen=True, slots=True)
class Go2rtc:
    """The go2rtc server of a camera's options."""

    url: str
    username: str = ""
    password: str = field(default="", repr=False)

    @classmethod
    def from_options(cls, data: Mapping) -> Go2rtc | None:
        """None while no server is set."""
        if not (url := data.get(CONF_GO2RTC_URL)):
            return None
        return cls(url, data.get(CONF_GO2RTC_USER) or "", data.get(CONF_GO2RTC_PASSWORD) or "")

    async def request(self, hass: HomeAssistant, method: str, missing_ok: bool = False, **params: str) -> dict | None:
        """Call go2rtc's streams API. None when it answers without JSON, or with
        `missing_ok` for a missing stream."""
        base = URL(self.url)
        url = base.with_path(base.path.rstrip("/") + "/api/streams")
        headers = {}
        if self.username or self.password:
            login = base64.b64encode(f"{self.username}:{self.password}".encode()).decode()
            headers["Authorization"] = f"Basic {login}"
        session = async_get_clientsession(hass)
        try:
            async with session.request(method, url, params=params, headers=headers, timeout=_TIMEOUT) as r:
                if r.status == 404 and missing_ok:
                    return None
                if r.status in (401, 403):
                    raise TalkError("speaker_auth")
                if r.status >= 400:
                    raise TalkError("speaker_failed", (await r.text()).strip() or f"HTTP {r.status}")
                if r.content_type == "application/json":
                    return await r.json()
                return None
        except (ClientError, TimeoutError, ValueError) as e:
            raise TalkError("speaker_failed", str(e) or type(e).__name__) from e

    async def check(self, hass: HomeAssistant) -> str | None:
        """The setup form's error for this server, or None when it answers."""
        if not is_web_url(self.url):
            return "go2rtc_url"
        try:
            streams = await self.request(hass, "GET")
        except TalkError as e:
            return "go2rtc_auth" if e.key == "speaker_auth" else "go2rtc_unreachable"
        if streams is None:
            return "go2rtc_unreachable"  # something else answers there
        return None


def has_two_way_audio(hass: HomeAssistant, camera: str) -> bool:
    """Whether the camera's integration says the camera and its stream take
    audio back (Home Assistant 2026.11 and later; Reolink over RTSP)."""
    component = hass.data.get("camera")
    entity = component.get_entity(camera) if component is not None else None
    caps = getattr(entity, "camera_entity_capabilities", None)
    return bool(getattr(caps, "two_way_audio", False))


class ClipView(HomeAssistantView):
    """Serves rendered clips to go2rtc. The token is the access control: go2rtc
    fetches without Home Assistant credentials, as it does a TTS proxy URL."""

    url = CLIP_PATH.replace("{token}", "{token:[A-Za-z0-9_-]+}")
    name = f"api:{DOMAIN}:speaker"
    requires_auth = False

    async def get(self, request: web.Request, token: str) -> web.Response:
        clip = request.app["hass"].data.get(CLIPS, {}).get(token)
        if clip is None or clip[1] < time.monotonic():
            return web.Response(status=404)
        return web.Response(body=clip[0], content_type="audio/wav")


def register_view(hass: HomeAssistant) -> None:
    if hass.http is not None and CLIPS not in hass.data:
        hass.http.register_view(ClipView())
    hass.data.setdefault(CLIPS, {})


def is_web_url(url: str) -> bool:
    """http or https with a host: ffmpeg also opens files, devices and more."""
    try:
        u = URL(url)
    except ValueError:
        return False
    return u.scheme in ("http", "https") and bool(u.host)


async def render(hass: HomeAssistant, url: str) -> bytes:
    """`url` decoded to mono 16 kHz WAV with PAD_S of silence at the end."""
    if not is_web_url(url):
        raise TalkError("speaker_bad_url")
    binary = "ffmpeg"
    # the ffmpeg integration's binary when it is set up (its library may be missing)
    with contextlib.suppress(ImportError, ValueError):
        from homeassistant.components.ffmpeg import get_ffmpeg_manager

        binary = get_ffmpeg_manager(hass).binary
    args = [
        binary,
        "-hide_banner",
        "-v",
        "error",
        "-protocol_whitelist",
        PROTOCOLS,
        "-i",
        url,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    args += ["-af", f"apad=pad_dur={PAD_S}", "-f", "wav", "-"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
    except OSError as e:
        raise TalkError("speaker_failed", f"ffmpeg: {e}") from e
    try:
        out, err = await asyncio.wait_for(proc.communicate(), RENDER_TIMEOUT_S)
    except TimeoutError as e:
        proc.kill()
        raise TalkError("speaker_failed", "ffmpeg took too long to read the media") from e
    if proc.returncode != 0 or len(out) <= 44:  # a WAV header and nothing else
        detail = err.decode(errors="replace").strip().splitlines()
        raise TalkError(
            "speaker_failed", f"ffmpeg could not read the media: {detail[-1] if detail else proc.returncode}"
        )
    if len(out) > MAX_CLIP_BYTES:
        raise TalkError("speaker_failed", "the media is too long for the speaker")
    return _with_sizes(out)


def _with_sizes(wav: bytes) -> bytes:
    """ffmpeg writing to a pipe cannot go back to fill in the RIFF and data
    sizes: fill them in now that the whole clip is here."""
    out = bytearray(wav)
    out[4:8] = (len(out) - 8).to_bytes(4, "little")
    pos = 12
    while pos + 8 <= len(out):
        size = int.from_bytes(out[pos + 4 : pos + 8], "little")
        if out[pos : pos + 4] == b"data":
            out[pos + 4 : pos + 8] = (len(out) - pos - 8).to_bytes(4, "little")
            break
        pos += 8 + size + (size & 1)
    return bytes(out)


class Talkback:
    """One camera's speaker, as a go2rtc stream named `name`."""

    def __init__(self, hass: HomeAssistant, camera: str, name: str, server: Go2rtc | None) -> None:
        self.hass = hass
        self.camera = camera
        self.name = name
        self.server = server
        self._source: str | None = None  # the source this stream was added with

    async def play(self, url: str) -> None:
        """Start playing `url` (http or https). Returns once go2rtc has
        the camera's backchannel; playing goes on in go2rtc. A new clip stops
        the one still playing."""
        source = await async_get_stream_source(self.hass, self.camera)
        if not source or URL(source).scheme not in ("rtsp", "rtsps"):
            raise TalkError("speaker_no_rtsp")
        clip_url = self._serve(await render(self.hass, url))
        if source != self._source or not await self._exists():
            # PATCH, unlike PUT, does not write the camera's login to go2rtc's config file
            await self._request("PATCH", name=self.name, src=source)
            self._source = source
        await self._request("POST", dst=self.name, src=f"ffmpeg:{clip_url}#audio=auto#input=file")

    def _serve(self, wav: bytes) -> str:
        """Keep the clip for go2rtc to fetch, and forget expired ones."""
        clips = self.hass.data.setdefault(CLIPS, {})
        now = time.monotonic()
        for token in [t for t, (_, expires) in clips.items() if expires < now]:
            del clips[token]
        token = secrets.token_urlsafe(24)
        clips[token] = (wav, now + CLIP_TTL_S)
        try:  # go2rtc runs next to Home Assistant: the internal URL first
            base = get_url(self.hass, allow_external=False)
        except NoURLAvailableError:
            try:
                base = get_url(self.hass)
            except NoURLAvailableError as e:
                raise TalkError("speaker_failed", "Home Assistant has no URL for go2rtc to fetch the clip from") from e
        return base + CLIP_PATH.format(token=token)

    async def stop(self) -> None:
        """Play nothing: go2rtc stops what it is playing into the stream."""
        if await self._exists():
            await self._request("POST", dst=self.name, src="")

    async def playing(self) -> bool:
        """A clip being played shows as a second producer next to the camera."""
        info = await self._request("GET", src=self.name, missing_ok=True)
        return isinstance(info, dict) and len(info.get("producers") or []) > 1

    async def remove(self) -> None:
        if self.server is None:
            return
        try:
            await self._request("DELETE", src=self.name, missing_ok=True)
        except TalkError as e:
            _LOGGER.debug("%s: could not remove go2rtc stream: %s", self.camera, e)
        self._source = None

    async def _exists(self) -> bool:
        return await self._request("GET", src=self.name, missing_ok=True) is not None

    async def _request(self, method: str, missing_ok: bool = False, **params: str) -> dict | None:
        if self.server is None:
            raise TalkError("speaker_no_go2rtc")
        return await self.server.request(self.hass, method, missing_ok, **params)
