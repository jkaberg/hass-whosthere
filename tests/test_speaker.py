"""The camera's speaker: the RTSP session, the media player, and the camera option."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
from itertools import pairwise
import re
import shutil
import struct
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import quote

from aiohttp import web
from aiohttp.test_utils import TestServer
from homeassistant import config_entries
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.whosthere import media_player as mp
from custom_components.whosthere.backchannel import TalkError, Track, find_track
from custom_components.whosthere.const import CONF_CAMERA, CONF_SPEAKER, CONF_TRIGGERS, DOMAIN
from custom_components.whosthere.talk import PAD_S, Talkback, has_two_way_audio, render
from tests.test_ha import CAMERA, SERVER, library  # noqa: F401  (fixture)

USER, PASSWORD = "admin", "p@ss word"
SOURCE = "custom_components.whosthere.talk.async_get_stream_source"
RENDER = "custom_components.whosthere.talk.render"
AUDIO = bytes(range(256)) * 5  # 0.16 s at 8 kHz
SDP = """v=0
m=video 0 RTP/AVP 96
a=rtpmap:96 H264/90000
a=recvonly
a=control:track1
m=audio 0 RTP/AVP 97
a=rtpmap:97 MPEG4-GENERIC/16000
a=recvonly
a=control:track2
m=audio 0 RTP/AVP 0
a=control:track3
a=rtpmap:0 PCMU/8000
a=sendonly
"""


class FakeCamera:
    """An RTSP camera with a speaker, answering as a Reolink doorbell does."""

    def __init__(self) -> None:
        self.sdp = SDP
        self.status: dict[str, int] = {}  # method: answer with this instead
        self.requests: list[tuple[str, str]] = []
        self.packets: list[bytes] = []
        self.hang_up_after: int | None = None  # packets
        self.auth = 'Digest realm="cam", nonce="abc"'
        self.port = 0

    @property
    def source(self) -> str:
        return f"rtsp://{USER}:{quote(PASSWORD)}@127.0.0.1:{self.port}/Preview_01_main"

    @property
    def methods(self) -> list[str]:
        return [m for m, _ in self.requests]

    def _login_ok(self, method: str, url: str, header: str) -> bool:
        if self.auth.startswith("Basic"):
            return header == "Basic " + base64.b64encode(f"{USER}:{PASSWORD}".encode()).decode()
        p = dict(re.findall(r'(\w+)="?([^",]+)"?', header))

        def h(t: str) -> str:
            return hashlib.md5(t.encode()).hexdigest()

        middle = f"abc:{p.get('nc')}:{p.get('cnonce')}:auth" if "qop" in self.auth else "abc"
        return p.get("response") == h(f"{h(f'{USER}:cam:{PASSWORD}')}:{middle}:{h(f'{method}:{url}')}")

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionError):
            while True:
                if (first := await reader.readexactly(1)) == b"$":
                    channel, size = struct.unpack("!BH", await reader.readexactly(3))
                    assert channel == 4  # the one SETUP answered with
                    self.packets.append(await reader.readexactly(size))
                    if len(self.packets) == self.hang_up_after:
                        break
                    continue
                lines = (first + await reader.readuntil(b"\r\n\r\n")).decode().strip().split("\r\n")
                method, url, _ = lines[0].split()
                head = dict(line.split(": ", 1) for line in lines[1:])
                assert "@" not in url  # the login never goes in the request line
                body, extra = "", ""
                if not self._login_ok(method, url, head.get("Authorization", "")):
                    status, extra = 401, f"WWW-Authenticate: {self.auth}\r\n"
                else:
                    self.requests.append((method, url))
                    status = self.status.get(method, 200)
                    if method == "DESCRIBE":
                        assert head["Require"] == "www.onvif.org/ver20/backchannel"
                        body = self.sdp
                    elif method == "SETUP":
                        extra = "Session: 77;timeout=60\r\nTransport: RTP/AVP/TCP;unicast;interleaved=4-5\r\n"
                    else:
                        assert head["Session"] == "77"
                if method == "PLAY":  # media may come before the answer
                    writer.write(b"$\x05\x00\x02hi")
                writer.write(
                    f"RTSP/1.0 {status} X\r\nCSeq: {head['CSeq']}\r\n{extra}"
                    f"Content-Length: {len(body)}\r\n\r\n{body}".encode()
                )
        writer.close()


@pytest.fixture
async def camera(hass: HomeAssistant, socket_enabled):
    """The camera, with media that is rendered already."""
    fake = FakeCamera()
    server = await asyncio.start_server(fake.serve, "127.0.0.1", 0)
    fake.port = server.sockets[0].getsockname()[1]
    fake.render = AsyncMock(return_value=AUDIO)
    with patch(SOURCE, AsyncMock(side_effect=lambda *_: fake.source)), patch(RENDER, fake.render):
        yield fake
    server.close()


async def until(condition) -> None:
    async with asyncio.timeout(5):
        while not condition():  # noqa: ASYNC110
            await asyncio.sleep(0.01)


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    yield


# ------------------------------------------------------------------ the RTSP session


@pytest.mark.parametrize(
    "auth", ['Digest realm="cam", nonce="abc"', 'Digest realm="cam", nonce="abc", qop="auth"', 'Basic realm="cam"']
)
async def test_play_sends_the_clip_at_its_own_pace(hass: HomeAssistant, camera, auth: str) -> None:
    camera.auth = auth
    idle = Mock()
    talk = Talkback(hass, "camera.door", idle)
    start = time.monotonic()
    assert await talk.play("http://ha/a.mp3")
    assert not idle.called
    await until(lambda: idle.called and "TEARDOWN" in camera.methods)
    assert time.monotonic() - start >= len(AUDIO) / 8000
    assert camera.methods == ["DESCRIBE", "SETUP", "PLAY", "TEARDOWN"]
    assert camera.requests[1][1].endswith("/Preview_01_main/track3")
    assert camera.render.call_args.args[2] == Track("track3", 0, "PCMU", 8000)
    assert b"".join(p[12:] for p in camera.packets) == AUDIO
    heads = [struct.unpack("!BBHII", p[:12]) for p in camera.packets]
    assert [h[1] for h in heads] == [0x80] + [0] * (len(heads) - 1)  # marker first, then PCMU
    assert {(b[2] - a[2]) & 0xFFFF for a, b in pairwise(heads)} == {1}
    assert {(b[3] - a[3]) & 0xFFFFFFFF for a, b in pairwise(heads)} == {320}


async def test_a_new_clip_or_stop_hangs_up(hass: HomeAssistant, camera) -> None:
    camera.render.return_value = bytes(8000 * 60)
    idle = Mock()
    talk = Talkback(hass, "camera.door", idle)
    assert await talk.play("http://ha/a.mp3")
    assert await talk.play("http://ha/b.mp3")
    assert idle.call_count == 1
    await talk.stop()
    assert idle.call_count == 2
    await until(lambda: camera.methods.count("TEARDOWN") == 2)
    await talk.stop()  # nothing playing, no error


async def test_stop_while_hanging_up_still_ends_idle(hass: HomeAssistant, camera) -> None:
    hanging_up = asyncio.Event()

    async def close(self) -> None:
        hanging_up.set()
        await asyncio.sleep(30)

    idle = Mock()
    talk = Talkback(hass, "camera.door", idle)
    with patch("custom_components.whosthere.talk.Backchannel.close", close):
        await talk.play("http://ha/a.mp3")
        await hanging_up.wait()
        await talk.stop()
    assert idle.called


async def test_a_call_that_is_overtaken_does_not_play(hass: HomeAssistant, camera) -> None:
    async def slow(hass, url, track):
        await asyncio.sleep(30 if url.endswith("a.mp3") else 0)
        return AUDIO

    camera.render.side_effect = slow
    talk = Talkback(hass, "camera.door", Mock())
    first = asyncio.create_task(talk.play("http://ha/a.mp3"))
    await until(lambda: camera.render.called)
    assert await talk.play("http://ha/b.mp3")
    assert await first is False
    assert camera.methods.count("PLAY") == 1
    await talk.stop()


@pytest.mark.parametrize(
    ("change", "key"),
    [
        ({"sdp": SDP.replace("a=sendonly\n", "")}, "speaker_no_backchannel"),
        ({"sdp": SDP.replace("AVP 0\n", "AVP 98\n").replace(":0 PCMU/8000", ":98 OPUS/48000")}, "speaker_codec"),
        ({"status": {"DESCRIBE": 551}}, "speaker_no_backchannel"),
        ({"status": {"PLAY": 453}}, "speaker_failed"),
        ({"auth": 'Digest realm="other", nonce="abc"'}, "speaker_failed"),  # refuses the login
        ({"port": 1}, "speaker_failed"),
    ],
)
async def test_play_says_why_it_failed(hass: HomeAssistant, camera, change: dict, key: str) -> None:
    for k, v in change.items():
        setattr(camera, k, v)
    idle = Mock()
    with pytest.raises(TalkError) as e:
        await Talkback(hass, "camera.door", idle).play("http://ha/a.mp3")
    assert e.value.key == key and PASSWORD not in str(e.value)
    await until(lambda: idle.called)
    assert not camera.packets


async def test_play_needs_rtsp(hass: HomeAssistant, camera) -> None:
    for source in ("http://cam/flv", None):
        with patch(SOURCE, AsyncMock(return_value=source)), pytest.raises(TalkError) as e:
            await Talkback(hass, "camera.door", Mock()).play("http://ha/a.mp3")
        assert e.value.key == "speaker_no_rtsp"


async def test_camera_that_hangs_up_ends_the_clip(hass: HomeAssistant, camera, caplog) -> None:
    camera.hang_up_after = 2
    camera.render.return_value = bytes(8000 * 60)
    idle = Mock()
    assert await Talkback(hass, "camera.door", idle).play("http://ha/a.mp3")
    await until(lambda: idle.called)
    assert "stopped early" in caplog.text


def test_find_track() -> None:
    # no rtpmap: payload type 8 is PCMA by definition
    assert find_track("m=audio 0 RTP/AVP 8\r\na=sendonly\r\na=control:t\r\n") == Track("t", 8, "PCMA", 8000)


async def test_has_two_way_audio(hass: HomeAssistant) -> None:
    cam = SimpleNamespace(camera_entity_capabilities=SimpleNamespace(two_way_audio=True))
    hass.data["camera"] = SimpleNamespace(get_entity=lambda e: cam if e == "camera.door" else None)
    assert has_two_way_audio(hass, "camera.door") and not has_two_way_audio(hass, "camera.other")
    cam.camera_entity_capabilities = None  # Home Assistant before two-way audio
    assert not has_two_way_audio(hass, "camera.door")


# ------------------------------------------------------------------ media player


def entry_with_speaker(speaker: bool) -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        version=2,
        data={"backend": "immich", **SERVER, "owner": "u1"},
        subentries_data=[
            ConfigSubentryData(
                data={**CAMERA, CONF_SPEAKER: speaker},
                subentry_type="camera",
                title="Door",
                unique_id="camera.door",
            )
        ],
    )


async def test_speaker_plays_stops_and_reports_errors(hass: HomeAssistant, library, camera) -> None:  # noqa: F811
    entry = entry_with_speaker(True)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    sub_id = next(iter(entry.subentries))
    eid = er.async_get(hass).async_get_entity_id("media_player", DOMAIN, f"{sub_id}_speaker")
    data = {"entity_id": eid, "media_content_id": "http://example.com/hei.mp3", "media_content_type": "music"}
    assert hass.states.get(eid).state == "idle"

    await hass.services.async_call("media_player", "play_media", {**data, "announce": True}, blocking=True)
    assert hass.states.get(eid).state == "playing"
    assert hass.states.get(eid).attributes["media_content_id"] == "http://example.com/hei.mp3"
    await until(lambda: hass.states.get(eid).state == "idle")
    assert b"".join(p[12:] for p in camera.packets) == AUDIO

    camera.render.return_value = bytes(8000 * 60)
    await hass.services.async_call("media_player", "play_media", data, blocking=True)
    await hass.services.async_call("media_player", "media_stop", {"entity_id": eid}, blocking=True)
    assert hass.states.get(eid).state == "idle"

    camera.status = {"PLAY": 453}
    with pytest.raises(HomeAssistantError) as e:
        await hass.services.async_call("media_player", "play_media", data, blocking=True)
    assert e.value.translation_key == "speaker_failed"
    assert hass.states.get(eid).state == "idle"

    camera.status = {}
    await hass.services.async_call("media_player", "play_media", data, blocking=True)
    assert await hass.config_entries.async_unload(entry.entry_id)  # hangs up too
    await until(lambda: camera.methods.count("TEARDOWN") == 4)


@pytest.mark.parametrize(
    "media", ["file:///config/secrets.yaml", "concat:/a|/b", "rtsp://cam/x", "/etc/passwd\n", "x.mp3"]
)
async def test_speaker_refuses_anything_but_http(hass: HomeAssistant, library, camera, media: str) -> None:  # noqa: F811
    entry = entry_with_speaker(True)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    eid = er.async_get(hass).async_get_entity_id("media_player", DOMAIN, f"{next(iter(entry.subentries))}_speaker")
    data = {"entity_id": eid, "media_content_id": media, "media_content_type": "music"}
    with patch.object(mp, "async_process_play_media_url", lambda hass, m: m), pytest.raises(HomeAssistantError) as e:
        await hass.services.async_call("media_player", "play_media", data, blocking=True)
    assert e.value.translation_key == "speaker_bad_url"
    assert not camera.render.called and not camera.requests
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_speaker_is_opt_in_and_goes_when_turned_off(hass: HomeAssistant, library, camera) -> None:  # noqa: F811
    entry = entry_with_speaker(False)
    entry.add_to_hass(hass)
    reg = er.async_get(hass)
    sub_id = next(iter(entry.subentries))
    reg.async_get_or_create("media_player", DOMAIN, f"{sub_id}_speaker", config_entry=entry)  # was on before
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert reg.async_get_entity_id("media_player", DOMAIN, f"{sub_id}_speaker") is None
    assert await hass.config_entries.async_unload(entry.entry_id)


# ------------------------------------------------------------------ camera option


@pytest.mark.parametrize("talks", [True, False])
async def test_speaker_offered_only_for_a_camera_with_two_way_audio(
    hass: HomeAssistant,
    library,  # noqa: F811
    camera,
    talks: bool,
) -> None:
    entry = entry_with_speaker(False)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    hass.states.async_set("camera.garden", "idle")
    with patch("custom_components.whosthere.config_flow.has_two_way_audio", return_value=talks):
        r = await hass.config_entries.subentries.async_init(
            (entry.entry_id, "camera"), context={"source": config_entries.SOURCE_USER}
        )
        r = await hass.config_entries.subentries.async_configure(r["flow_id"], {CONF_CAMERA: "camera.garden"})
        keys = {str(k) for k in r["data_schema"].schema}
        assert (CONF_SPEAKER in keys) is talks
        answer = {CONF_TRIGGERS: ["binary_sensor.person"], **({CONF_SPEAKER: True} if talks else {})}
        r = await hass.config_entries.subentries.async_configure(r["flow_id"], answer)
        assert r["type"] == "create_entry"
    sub = next(s for s in entry.subentries.values() if s.data[CONF_CAMERA] == "camera.garden")
    assert sub.data.get(CONF_SPEAKER, False) is talks
    await hass.async_block_till_done()
    assert await hass.config_entries.async_unload(entry.entry_id)


# ------------------------------------------------------------------ clip rendering


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize(("codec", "zero"), [("PCMU", {0xFF, 0x7F}), ("PCMA", {0xD5, 0x55})])
async def test_render_adds_silence_after_the_clip(
    hass: HomeAssistant, tmp_path, socket_enabled, codec: str, zero: set[int]
) -> None:
    """The camera drops what it buffered when the session closes: the clip must
    end in silence long enough for the last words to play."""
    src = tmp_path / "hei.wav"
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=1000:d=1", str(src)
    )
    await proc.wait()
    # a playlist is media too, and may not lead ffmpeg to a local file
    (tmp_path / "local.m3u8").write_text(
        f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile://{src}\n#EXT-X-ENDLIST\n"
    )
    track = Track("t", 0, codec, 8000)
    app = web.Application()
    app.router.add_static("/", tmp_path)
    async with TestServer(app) as server:
        out = await render(hass, str(server.make_url("/hei.wav")), track)
        for name in ("missing.mp3", "local.m3u8"):
            with pytest.raises(TalkError) as e:
                await render(hass, str(server.make_url(f"/{name}")), track)
            assert e.value.key == "speaker_failed"
    assert len(out) / 8000 == pytest.approx(1 + PAD_S, abs=0.05)
    assert len(set(out[:8000]) - zero) > 5  # the tone
    assert set(out[int(1.2 * 8000) :]) <= zero  # silence after it

    for url in (str(src), f"file://{src}"):
        with pytest.raises(TalkError) as e:
            await render(hass, url, track)
        assert e.value.key == "speaker_bad_url"
