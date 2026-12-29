"""The camera's speaker: go2rtc calls, the media player, and the camera option."""

from __future__ import annotations

import re
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from homeassistant import config_entries
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.whosthere import media_player as mp
from custom_components.whosthere.const import (
    CONF_CAMERA,
    CONF_GO2RTC_PASSWORD,
    CONF_GO2RTC_URL,
    CONF_GO2RTC_USER,
    CONF_SPEAKER,
    CONF_TRIGGERS,
    DOMAIN,
)
from custom_components.whosthere.talk import (
    CLIPS,
    PAD_S,
    ClipView,
    Go2rtc,
    Talkback,
    TalkError,
    has_two_way_audio,
    render,
)
from tests.test_ha import CAMERA, SERVER, library  # noqa: F401  (fixture)

SERVER_URL = "http://localhost:11984/"
GO2RTC = {CONF_GO2RTC_URL: SERVER_URL, CONF_GO2RTC_USER: "u", CONF_GO2RTC_PASSWORD: "p"}
RTSP = "rtsp://u:p@10.0.0.2:554/Preview_01_main"
SOURCE = "custom_components.whosthere.talk.async_get_stream_source"
WAV = b"RIFF" + bytes(100)
CLIP_SRC = re.compile(r"ffmpeg:http://ha:8123/api/whosthere/speaker/([A-Za-z0-9_-]{20,})\.wav#audio=auto#input=file")


class FakeGo2rtc:
    """go2rtc's /api/streams as v1.9 answers it."""

    def __init__(self) -> None:
        self.streams: dict[str, str] = {}
        self.calls: list[tuple[str, dict]] = []
        self.playing = False
        self.fail: str | None = None
        self.status: int | None = None  # answer everything with this

    def request(self, method, url, params=None, headers=None, timeout=None):
        assert str(url) == "http://localhost:11984/api/streams"
        if self.status or headers != {"Authorization": "Basic dTpw"}:  # u:p
            return _Response(self.status or 401, "")
        params = dict(params or {})
        self.calls.append((method, params))
        return _Response(*self._answer(method, params))

    def _answer(self, method: str, p: dict) -> tuple[int, object]:
        if method == "GET" and "src" not in p:
            return 200, dict(self.streams)
        if method == "GET":
            if p["src"] not in self.streams:
                return 404, ""
            return 200, {"producers": [{"url": "rtsp://***@x"}] + ([{"id": 9}] if self.playing else [])}
        if method == "PATCH":  # PUT would write the source to go2rtc.yaml
            self.streams[p["name"]] = p["src"]
            return 200, ""
        if method == "POST":
            if self.fail:
                return 500, self.fail
            self.playing = bool(p["src"])
            return 200, {"producers": []}
        self.streams.pop(p["src"], None)  # DELETE
        return 200, ""

    def methods(self) -> list[str]:
        return [m for m, _ in self.calls]


class _Response:
    def __init__(self, status: int, body: object) -> None:
        self.status = status
        self.body = body
        self.content_type = "application/json" if isinstance(body, dict) else "text/plain"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return self.body

    async def text(self):
        return str(self.body)


@pytest.fixture
def go2rtc(hass: HomeAssistant) -> FakeGo2rtc:
    fake = FakeGo2rtc()
    fake.render = AsyncMock(return_value=WAV)
    with (
        patch(SOURCE, AsyncMock(return_value=RTSP)),
        patch("custom_components.whosthere.talk.render", fake.render),
        patch("custom_components.whosthere.talk.async_get_clientsession", return_value=fake),
        patch("custom_components.whosthere.talk.get_url", return_value="http://ha:8123"),
    ):
        yield fake


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    yield


# ------------------------------------------------------------------ go2rtc calls


async def test_play_serves_a_padded_clip_and_lets_go2rtc_pick_the_codec(hass: HomeAssistant, go2rtc) -> None:
    talk = Talkback(hass, "camera.door", "whosthere_s1_speaker", Go2rtc.from_options(GO2RTC))
    await talk.play("http://ha:8123/api/tts_proxy/abc.mp3")
    await talk.play("http://ha:8123/media/hei og hå.mp3")
    assert go2rtc.streams == {"whosthere_s1_speaker": RTSP}
    assert go2rtc.methods().count("PATCH") == 1
    # Home Assistant renders the media itself and go2rtc gets a clip URL of ours,
    # which has no spaces (go2rtc refuses them) and no `#`
    assert [c.args[1] for c in go2rtc.render.call_args_list] == [
        "http://ha:8123/api/tts_proxy/abc.mp3",
        "http://ha:8123/media/hei og hå.mp3",
    ]
    posts = [p for m, p in go2rtc.calls if m == "POST"]
    tokens = [CLIP_SRC.fullmatch(p["src"]).group(1) for p in posts]
    assert {p["dst"] for p in posts} == {"whosthere_s1_speaker"}
    assert len(set(tokens)) == 2 and all(hass.data[CLIPS][t][0] == WAV for t in tokens)
    assert await talk.playing()
    await talk.stop()
    assert not await talk.playing()


async def test_play_adds_the_stream_again_after_go2rtc_restarts(hass: HomeAssistant, go2rtc) -> None:
    talk = Talkback(hass, "camera.door", "s", Go2rtc.from_options(GO2RTC))
    await talk.play("http://ha/a.mp3")
    go2rtc.streams.clear()  # go2rtc restarted with Home Assistant's own config
    await talk.play("http://ha/a.mp3")
    assert go2rtc.methods().count("PATCH") == 2


async def test_play_needs_rtsp_and_go2rtc(hass: HomeAssistant, go2rtc) -> None:
    talk = Talkback(hass, "camera.door", "s", Go2rtc.from_options(GO2RTC))
    with patch(SOURCE, AsyncMock(return_value="http://cam/flv")), pytest.raises(TalkError) as e:
        await talk.play("http://ha/a.mp3")
    assert e.value.key == "speaker_no_rtsp"
    go2rtc.fail = "can't find consumer"
    with pytest.raises(TalkError) as e:
        await talk.play("http://ha/a.mp3")
    assert (e.value.key, e.value.detail) == ("speaker_failed", "can't find consumer")
    talk = Talkback(hass, "camera.door", "s", Go2rtc.from_options({}))
    with pytest.raises(TalkError) as e:
        await talk.play("http://ha/a.mp3")
    assert e.value.key == "speaker_no_go2rtc"
    await talk.remove()  # nothing to remove from, no error


async def test_has_two_way_audio(hass: HomeAssistant) -> None:
    cam = SimpleNamespace(camera_entity_capabilities=SimpleNamespace(two_way_audio=True))
    hass.data["camera"] = SimpleNamespace(get_entity=lambda e: cam if e == "camera.door" else None)
    assert has_two_way_audio(hass, "camera.door") and not has_two_way_audio(hass, "camera.other")
    cam.camera_entity_capabilities = None  # Home Assistant before two-way audio
    assert not has_two_way_audio(hass, "camera.door")


async def test_server_check(hass: HomeAssistant, go2rtc) -> None:
    server = Go2rtc.from_options(GO2RTC)
    assert await server.check(hass) is None
    assert "p" not in repr(server).split("username=")[1].replace("password", "")
    assert await Go2rtc(SERVER_URL).check(hass) == "go2rtc_auth"
    for url in ("localhost:1984", "file:///etc/passwd", "http://"):
        assert await Go2rtc(url).check(hass) == "go2rtc_url"
    go2rtc.status = 200  # a web page, not go2rtc
    assert await server.check(hass) == "go2rtc_unreachable"
    go2rtc.status = 502
    assert await server.check(hass) == "go2rtc_unreachable"


# ------------------------------------------------------------------ media player


def entry_with_speaker(speaker: bool, server: dict = GO2RTC) -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        version=2,
        data={"backend": "immich", **SERVER, "owner": "u1"},
        subentries_data=[
            ConfigSubentryData(
                data={**CAMERA, CONF_SPEAKER: speaker, **server},
                subentry_type="camera",
                title="Door",
                unique_id="camera.door",
            )
        ],
    )


async def test_speaker_plays_until_go2rtc_is_done(hass: HomeAssistant, library, go2rtc) -> None:  # noqa: F811
    entry = entry_with_speaker(True)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    sub_id = next(iter(entry.subentries))
    eid = er.async_get(hass).async_get_entity_id("media_player", DOMAIN, f"{sub_id}_speaker")
    assert hass.states.get(eid).state == "idle"

    with patch.object(mp, "POLL_S", 0):
        await hass.services.async_call(
            "media_player",
            "play_media",
            {
                "entity_id": eid,
                "media_content_id": "http://example.com/hei.mp3",
                "media_content_type": "music",
                "announce": True,
            },
            blocking=True,
        )
        assert hass.states.get(eid).state == "playing"
        assert go2rtc.streams == {f"whosthere_{sub_id}_speaker": RTSP}
        go2rtc.playing = False  # go2rtc finished the clip
        await hass.async_block_till_done()
    assert hass.states.get(eid).state == "idle"

    go2rtc.fail = "can't find consumer"
    with pytest.raises(HomeAssistantError):
        await hass.services.async_call(
            "media_player",
            "play_media",
            {"entity_id": eid, "media_content_id": "http://example.com/hei.mp3", "media_content_type": "music"},
            blocking=True,
        )
    assert hass.states.get(eid).state == "idle"

    assert await hass.config_entries.async_unload(entry.entry_id)
    assert go2rtc.streams == {}  # its go2rtc stream goes with it


async def test_speaker_stop(hass: HomeAssistant, library, go2rtc) -> None:  # noqa: F811
    entry = entry_with_speaker(True)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    sub_id = next(iter(entry.subentries))
    eid = er.async_get(hass).async_get_entity_id("media_player", DOMAIN, f"{sub_id}_speaker")
    data = {"entity_id": eid, "media_content_id": "http://example.com/a.mp3", "media_content_type": "music"}
    await hass.services.async_call("media_player", "play_media", data, blocking=True)
    await hass.services.async_call("media_player", "media_stop", {"entity_id": eid}, blocking=True)
    assert hass.states.get(eid).state == "idle" and not go2rtc.playing
    assert [p for m, p in go2rtc.calls if m == "POST"][-1]["src"] == ""
    assert await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize(
    "media", ["file:///config/secrets.yaml", "concat:/a|/b", "rtsp://cam/x", "/etc/passwd\n", "x.mp3"]
)
async def test_speaker_refuses_anything_but_http(hass: HomeAssistant, library, go2rtc, media: str) -> None:  # noqa: F811
    entry = entry_with_speaker(True)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    eid = er.async_get(hass).async_get_entity_id("media_player", DOMAIN, f"{next(iter(entry.subentries))}_speaker")
    data = {"entity_id": eid, "media_content_id": media, "media_content_type": "music"}
    with patch.object(mp, "async_process_play_media_url", lambda hass, m: m), pytest.raises(HomeAssistantError) as e:
        await hass.services.async_call("media_player", "play_media", data, blocking=True)
    assert e.value.translation_key == "speaker_bad_url"
    assert not go2rtc.render.called and not go2rtc.streams
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_speaker_without_a_server_asks_for_one(hass: HomeAssistant, library, go2rtc) -> None:  # noqa: F811
    entry = entry_with_speaker(True, server={})  # set up before 0.2.0
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    sub = next(iter(entry.subentries.values()))
    eid = er.async_get(hass).async_get_entity_id("media_player", DOMAIN, f"{sub.subentry_id}_speaker")
    issue = (DOMAIN, f"speaker_server_{sub.subentry_id}")
    assert hass.states.get(eid).state == "unavailable"
    assert ir.async_get(hass).async_get_issue(*issue)

    r = await entry.start_subentry_reconfigure_flow(hass, sub.subentry_id)
    answer = {**CAMERA, CONF_SPEAKER: True, "tuning": {}}
    r = await hass.config_entries.subentries.async_configure(r["flow_id"], answer)
    assert r["step_id"] == "speaker"
    r = await hass.config_entries.subentries.async_configure(r["flow_id"], {CONF_GO2RTC_URL: SERVER_URL})
    assert r["errors"] == {"base": "go2rtc_auth"}
    r = await hass.config_entries.subentries.async_configure(r["flow_id"], GO2RTC)
    assert r["reason"] == "reconfigure_successful"
    await hass.async_block_till_done()
    assert hass.states.get(eid).state == "idle"
    assert not ir.async_get(hass).async_get_issue(*issue)
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_speaker_is_opt_in_and_goes_when_turned_off(hass: HomeAssistant, library, go2rtc) -> None:  # noqa: F811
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
    go2rtc,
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
        if talks:
            assert r["step_id"] == "speaker"
            r = await hass.config_entries.subentries.async_configure(r["flow_id"], GO2RTC)
    sub = next(s for s in entry.subentries.values() if s.data[CONF_CAMERA] == "camera.garden")
    assert sub.data.get(CONF_SPEAKER, False) is talks
    assert sub.data.get(CONF_GO2RTC_URL) == (SERVER_URL if talks else None)
    await hass.async_block_till_done()
    assert await hass.config_entries.async_unload(entry.entry_id)


# ------------------------------------------------------------------ clip rendering and serving


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
async def test_render_adds_silence_after_the_clip(hass: HomeAssistant, tmp_path, socket_enabled) -> None:
    """The camera drops what it buffered when the session closes: the clip must
    end in silence long enough for the last words to play."""
    import asyncio
    import wave

    src = tmp_path / "hei.wav"
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=1000:d=1", str(src)
    )
    await proc.wait()
    out = tmp_path / "out.wav"
    # a playlist is media too, and may not lead ffmpeg to a local file
    (tmp_path / "local.m3u8").write_text(
        f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile://{src}\n#EXT-X-ENDLIST\n"
    )
    app = web.Application()
    app.router.add_static("/", tmp_path)
    async with TestServer(app) as server:
        out.write_bytes(await render(hass, str(server.make_url("/hei.wav"))))
        for name in ("missing.mp3", "local.m3u8"):
            with pytest.raises(TalkError) as e:
                await render(hass, str(server.make_url(f"/{name}")))
            assert e.value.key == "speaker_failed"
    with wave.open(str(out)) as w:
        assert (w.getnchannels(), w.getframerate()) == (1, 16000)
        seconds = w.getnframes() / 16000
        w.setpos(int(1.2 * 16000))
        tail = w.readframes(16000)
    assert seconds == pytest.approx(1 + PAD_S, abs=0.05)
    assert set(tail) == {0}  # silence after the tone

    for url in (str(src), f"file://{src}"):
        with pytest.raises(TalkError) as e:
            await render(hass, url)
        assert e.value.key == "speaker_bad_url"


async def test_clip_view_serves_a_known_token_until_it_expires(hass: HomeAssistant) -> None:
    import time

    hass.data[CLIPS] = {"good": (WAV, time.monotonic() + 60), "old": (WAV, time.monotonic() - 1)}
    view = ClipView()
    request = SimpleNamespace(app={"hass": hass})
    ok = await view.get(request, "good")
    assert ok.status == 200 and ok.body == WAV and ok.content_type == "audio/wav"
    assert (await view.get(request, "old")).status == 404
    assert (await view.get(request, "guess")).status == 404
