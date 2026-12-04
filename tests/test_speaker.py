"""The camera's speaker: go2rtc calls, the media player, and the camera option."""

from __future__ import annotations

import re
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from homeassistant import config_entries
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.whosthere import media_player as mp
from custom_components.whosthere.const import CONF_CAMERA, CONF_SPEAKER, CONF_TRIGGERS, DOMAIN
from custom_components.whosthere.talk import (
    CLIPS,
    GO2RTC,
    PAD_S,
    ClipView,
    Talkback,
    TalkError,
    can_speak,
    has_two_way_audio,
    render,
)
from tests.test_ha import CAMERA, SERVER, library  # noqa: F401  (fixture)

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

    def request(self, method, url, params=None, timeout=None):
        assert str(url) == "http://localhost:11984/api/streams"
        params = dict(params or {})
        self.calls.append((method, params))
        return _Response(*self._answer(method, params))

    def _answer(self, method: str, p: dict) -> tuple[int, object]:
        if method == "GET":
            if p["src"] not in self.streams:
                return 404, ""
            return 200, {"producers": [{"url": "rtsp://***@x"}] + ([{"id": 9}] if self.playing else [])}
        if method == "PUT":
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
    hass.data[GO2RTC] = SimpleNamespace(url="http://localhost:11984/", session=fake)
    fake.render = AsyncMock(return_value=WAV)
    with (
        patch(SOURCE, AsyncMock(return_value=RTSP)),
        patch("custom_components.whosthere.talk.render", fake.render),
        patch("custom_components.whosthere.talk.get_url", return_value="http://ha:8123"),
    ):
        yield fake


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    yield


# ------------------------------------------------------------------ go2rtc calls


async def test_play_serves_a_padded_clip_and_lets_go2rtc_pick_the_codec(hass: HomeAssistant, go2rtc) -> None:
    talk = Talkback(hass, "camera.door", "whosthere_s1_speaker")
    await talk.play("http://ha:8123/api/tts_proxy/abc.mp3")
    await talk.play("http://ha:8123/media/hei og hå.mp3")
    assert go2rtc.streams == {"whosthere_s1_speaker": RTSP}
    assert go2rtc.methods().count("PUT") == 1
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
    talk = Talkback(hass, "camera.door", "s")
    await talk.play("http://ha/a.mp3")
    go2rtc.streams.clear()  # go2rtc restarted with Home Assistant's own config
    await talk.play("http://ha/a.mp3")
    assert go2rtc.methods().count("PUT") == 2


async def test_play_needs_rtsp_and_go2rtc(hass: HomeAssistant, go2rtc) -> None:
    talk = Talkback(hass, "camera.door", "s")
    with patch(SOURCE, AsyncMock(return_value="http://cam/flv")), pytest.raises(TalkError) as e:
        await talk.play("http://ha/a.mp3")
    assert e.value.key == "speaker_no_rtsp"
    go2rtc.fail = "can't find consumer"
    with pytest.raises(TalkError) as e:
        await talk.play("http://ha/a.mp3")
    assert (e.value.key, e.value.detail) == ("speaker_failed", "can't find consumer")
    del hass.data[GO2RTC]
    with pytest.raises(TalkError) as e:
        await talk.play("http://ha/a.mp3")
    assert e.value.key == "speaker_no_go2rtc"
    await talk.remove()  # nothing to remove from, no error


async def test_can_speak_needs_two_way_audio_and_go2rtc(hass: HomeAssistant) -> None:
    cam = SimpleNamespace(camera_entity_capabilities=SimpleNamespace(two_way_audio=True))
    hass.data["camera"] = SimpleNamespace(get_entity=lambda e: cam if e == "camera.door" else None)
    assert has_two_way_audio(hass, "camera.door") and not has_two_way_audio(hass, "camera.other")
    assert not can_speak(hass, "camera.door")  # no go2rtc
    hass.data[GO2RTC] = SimpleNamespace(url="http://localhost:11984/", session=object())
    assert can_speak(hass, "camera.door")
    cam.camera_entity_capabilities = None  # Home Assistant before two-way audio
    assert not can_speak(hass, "camera.door")


# ------------------------------------------------------------------ media player


def entry_with_speaker(speaker: bool) -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        version=2,
        data={"backend": "immich", **SERVER, "owner": "u1"},
        subentries_data=[
            ConfigSubentryData(
                data={**CAMERA, CONF_SPEAKER: speaker}, subentry_type="camera", title="Door", unique_id="camera.door"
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
    talks: bool,
) -> None:
    entry = entry_with_speaker(False)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    hass.states.async_set("camera.garden", "idle")
    with patch("custom_components.whosthere.config_flow.can_speak", return_value=talks):
        r = await hass.config_entries.subentries.async_init(
            (entry.entry_id, "camera"), context={"source": config_entries.SOURCE_USER}
        )
        r = await hass.config_entries.subentries.async_configure(r["flow_id"], {CONF_CAMERA: "camera.garden"})
        keys = {str(k) for k in r["data_schema"].schema}
        assert (CONF_SPEAKER in keys) is talks
        answer = {CONF_TRIGGERS: ["binary_sensor.person"], **({CONF_SPEAKER: True} if talks else {})}
        r = await hass.config_entries.subentries.async_configure(r["flow_id"], answer)
    sub = next(s for s in entry.subentries.values() if s.data[CONF_CAMERA] == "camera.garden")
    assert sub.data.get(CONF_SPEAKER, False) is talks
    await hass.async_block_till_done()
    assert await hass.config_entries.async_unload(entry.entry_id)


# ------------------------------------------------------------------ clip rendering and serving


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
async def test_render_adds_silence_after_the_clip(hass: HomeAssistant, tmp_path) -> None:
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
    out.write_bytes(await render(hass, str(src)))
    with wave.open(str(out)) as w:
        assert (w.getnchannels(), w.getframerate()) == (1, 16000)
        seconds = w.getnframes() / 16000
        w.setpos(int(1.2 * 16000))
        tail = w.readframes(16000)
    assert seconds == pytest.approx(1 + PAD_S, abs=0.05)
    assert set(tail) == {0}  # silence after the tone

    with pytest.raises(TalkError) as e:
        await render(hass, str(tmp_path / "missing.mp3"))
    assert e.value.key == "speaker_failed"


async def test_clip_view_serves_a_known_token_until_it_expires(hass: HomeAssistant) -> None:
    import time

    hass.data[CLIPS] = {"good": (WAV, time.monotonic() + 60), "old": (WAV, time.monotonic() - 1)}
    view = ClipView()
    request = SimpleNamespace(app={"hass": hass})
    ok = await view.get(request, "good")
    assert ok.status == 200 and ok.body == WAV and ok.content_type == "audio/wav"
    assert (await view.get(request, "old")).status == 404
    assert (await view.get(request, "guess")).status == 404
