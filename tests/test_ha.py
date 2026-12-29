"""Config flow, setup with camera subentries, and triggers, inside a test Home Assistant."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import re
from unittest.mock import AsyncMock, patch

from homeassistant import config_entries
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType, InvalidData
from homeassistant.exceptions import Unauthorized
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
import numpy as np
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_fire_time_changed

from custom_components.whosthere import config_flow
from custom_components.whosthere.const import (
    BACKEND_IMMICH,
    CONF_ALBUM,
    CONF_API_KEY,
    CONF_API_URL,
    CONF_ARCHIVE,
    CONF_BACKEND,
    CONF_CAMERA,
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
    CONF_STREAM_MODE,
    CONF_TRIGGERS,
    CONF_WARMUP,
    DOMAIN,
    STREAM_MOTION,
)
from custom_components.whosthere.immich import ImmichAuthError, ImmichError
from custom_components.whosthere.immich_db import ImmichSchemaError, ImmichUser
from custom_components.whosthere.models import FaceRecord

DB = "custom_components.whosthere.immich_db.ImmichDB"
ML = "custom_components.whosthere.immich.ImmichML"
API = "custom_components.whosthere.immich_api.ImmichAPI"
SERVER = {
    CONF_ML_URL: "http://ml:3003",
    CONF_DB_HOST: "database",
    CONF_DB_PORT: 5432,
    CONF_DB_USER: "ro",
    CONF_DB_PASSWORD: "pw",
    CONF_DB_NAME: "immich",
}
CAMERA = {
    CONF_CAMERA: "camera.door",
    CONF_TRIGGERS: ["binary_sensor.person", "event.ring"],
    CONF_WARMUP: ["binary_sensor.motion"],
    CONF_STREAM_MODE: STREAM_MOTION,
}
ANNA = np.ones(512, np.float32)


def form(data: dict, section: str, keys: tuple[str, ...]) -> dict:
    """Flat entry data as the form submits it, with `keys` inside a section."""
    return {**{k: v for k, v in data.items() if k not in keys}, section: {k: data[k] for k in keys if k in data}}


SERVER_FORM = form(SERVER, "connection", (CONF_DB_PORT, CONF_DB_USER, CONF_DB_NAME))


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    yield


@pytest.fixture(autouse=True)
def no_discovery():
    """Tests have no network: the connection form keeps its plain defaults."""
    with patch("custom_components.whosthere.config_flow.discover", AsyncMock(return_value={})):
        yield


class FakeCapture:
    instances: list[FakeCapture] = []

    def __init__(self, hass, camera, name, on_frame, is_busy, max_width):
        from homeassistant.components.camera import DOMAIN as _  # noqa: F401

        self.stats = type(
            "S",
            (),
            {
                "ready": True,
                "first_frame_ms": None,
                "connected": True,
                "connects": 1,
                "last_error": None,
                "decoded": 0,
                "emitted": 0,
                "dropped_busy": 0,
                "encode_ms": None,
            },
        )()
        self.active = []
        self.connected = []
        FakeCapture.instances.append(self)

    def start(self): ...
    def set_cycle(self, seconds):
        self.cycle = seconds

    async def async_stop(self): ...
    def keep_connected(self, until):
        self.connected.append(until)

    def activate(self, until, fps):
        self.active.append(until)

    def deactivate(self): ...
    async def snapshot(self):
        return None


@pytest.fixture
def library():
    with (
        patch(f"{DB}.revision", AsyncMock(return_value="r1")),
        patch(f"{DB}.model", AsyncMock(return_value="buffalo_l")),
        patch(f"{DB}.faces", AsyncMock(return_value=[FaceRecord("p1", "Anna", "f1", ANNA)])),
        patch(f"{ML}.detect", AsyncMock(return_value=([], 640, 480))),
        patch("custom_components.whosthere.engine.HACapture", FakeCapture),
    ):
        FakeCapture.instances.clear()
        yield


# ------------------------------------------------------------------ config flow


async def test_flow_creates_entry_for_the_only_user(hass: HomeAssistant) -> None:
    with (
        patch(f"{ML}.ping", AsyncMock(return_value=True)),
        patch(
            f"{DB}.users", AsyncMock(return_value=[ImmichUser("u1", "Joel", "j@x", 28), ImmichUser("u2", "", "e@x", 0)])
        ),
        patch(f"{DB}.probe", AsyncMock()),
        patch("custom_components.whosthere.async_setup_entry", AsyncMock(return_value=True)),
    ):
        r = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
        assert r["type"] is FlowResultType.FORM and r["step_id"] == "user"
        r = await hass.config_entries.flow.async_configure(r["flow_id"], SERVER_FORM)
        assert r["type"] is FlowResultType.MENU and r["step_id"] == "door"
        r = await hass.config_entries.flow.async_configure(r["flow_id"], {"next_step_id": "door_off"})
    assert r["type"] is FlowResultType.CREATE_ENTRY and r["title"] == "Immich (Joel)"
    assert r["data"] == {CONF_BACKEND: BACKEND_IMMICH, **SERVER, CONF_OWNER: "u1", CONF_DOOR: False}
    assert r["result"].unique_id == "database:5432/immich/u1"


async def test_flow_asks_whose_people_when_several(hass: HomeAssistant) -> None:
    users = [ImmichUser("u1", "Joel", "j@x", 28), ImmichUser("u2", "Kim", "k@x", 3)]
    with (
        patch(f"{ML}.ping", AsyncMock(return_value=True)),
        patch(f"{DB}.users", AsyncMock(return_value=users)),
        patch(f"{DB}.probe", AsyncMock()),
        patch("custom_components.whosthere.async_setup_entry", AsyncMock(return_value=True)),
    ):
        r = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
        r = await hass.config_entries.flow.async_configure(r["flow_id"], SERVER_FORM)
        assert r["step_id"] == "owner"
        r = await hass.config_entries.flow.async_configure(r["flow_id"], {CONF_OWNER: "u2"})
        r = await hass.config_entries.flow.async_configure(r["flow_id"], {"next_step_id": "door_off"})
    assert r["title"] == "Immich (Kim)" and r["data"][CONF_OWNER] == "u2"


DOOR = {
    CONF_API_URL: "http://immich:2283",
    CONF_API_KEY: "key",
    CONF_ALBUM: "Front door",
    CONF_ARCHIVE: True,
    CONF_DOOR_KINDS: "all",
    CONF_DOOR_IMAGE: "crop",
    CONF_KEEP_DAYS: 7,
    CONF_PER_HOUR: 20,
    CONF_DOOR_FACES: 10,
}
DOOR_OPTIONS = (CONF_ARCHIVE, CONF_DOOR_KINDS, CONF_DOOR_IMAGE, CONF_KEEP_DAYS, CONF_PER_HOUR, CONF_DOOR_FACES)


@pytest.mark.parametrize(
    ("version", "user", "album", "error"),
    [
        ((3, 4, 2), "u1", None, None),
        ((2, 0, 0), "u1", None, {CONF_API_URL: "api_old"}),
        ((3, 4, 2), "u2", None, {CONF_API_KEY: "api_wrong_user"}),
        ((3, 4, 2), "u1", ImmichAuthError("403"), {CONF_API_KEY: "api_auth"}),
        ((3, 4, 2), "u1", ImmichError("down"), {CONF_API_URL: "api_unreachable"}),
    ],
)
async def test_flow_door_album_is_an_optional_step(hass: HomeAssistant, version, user, album, error) -> None:
    find = AsyncMock(side_effect=album) if album else AsyncMock(return_value=None)
    with (
        patch(f"{ML}.ping", AsyncMock(return_value=True)),
        patch(f"{DB}.users", AsyncMock(return_value=[ImmichUser("u1", "Joel", "j@x", 28)])),
        patch(f"{DB}.probe", AsyncMock()),
        patch(f"{API}.version", AsyncMock(return_value=version)),
        patch(f"{API}.user_id", AsyncMock(return_value=user)),
        patch(f"{API}.find_album", find),
        patch("custom_components.whosthere.async_setup_entry", AsyncMock(return_value=True)),
    ):
        r = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
        r = await hass.config_entries.flow.async_configure(r["flow_id"], SERVER_FORM)
        r = await hass.config_entries.flow.async_configure(r["flow_id"], {"next_step_id": "door_settings"})
        assert r["step_id"] == "door_settings"
        r = await hass.config_entries.flow.async_configure(r["flow_id"], form(DOOR, "options", DOOR_OPTIONS))
    if error:
        assert r["type"] is FlowResultType.FORM and r["errors"] == error
    else:
        assert r["type"] is FlowResultType.CREATE_ENTRY
        assert r["data"] == {CONF_BACKEND: BACKEND_IMMICH, **SERVER, CONF_OWNER: "u1", **DOOR, CONF_DOOR: True}


async def test_reconfigure_turns_the_door_album_on(hass: HomeAssistant) -> None:
    entry = entry_with_camera()
    entry.add_to_hass(hass)
    with (
        patch(f"{ML}.ping", AsyncMock(return_value=True)),
        patch(f"{DB}.users", AsyncMock(return_value=[ImmichUser("u1", "Joel", "j@x", 28)])),
        patch(f"{API}.version", AsyncMock(return_value=(3, 4, 2))),
        patch(f"{API}.user_id", AsyncMock(return_value="u1")),
        patch(f"{API}.find_album", AsyncMock(return_value="a1")),
        patch("custom_components.whosthere.async_setup_entry", AsyncMock(return_value=True)),
    ):
        r = await entry.start_reconfigure_flow(hass)
        r = await hass.config_entries.flow.async_configure(r["flow_id"], SERVER_FORM)
        assert r["step_id"] == "door"
        r = await hass.config_entries.flow.async_configure(r["flow_id"], {"next_step_id": "door_settings"})
        r = await hass.config_entries.flow.async_configure(
            r["flow_id"], form({**DOOR, CONF_KEEP_DAYS: 0}, "options", DOOR_OPTIONS)
        )
        await hass.async_block_till_done()  # the reload runs inside the mocks
    assert r["type"] is FlowResultType.ABORT and r["reason"] == "reconfigure_successful"
    assert entry.data[CONF_DOOR] is True and entry.data[CONF_KEEP_DAYS] == 0
    assert entry.data[CONF_OWNER] == "u1"


async def test_flow_prefills_what_answers(hass: HomeAssistant) -> None:
    found = {CONF_ML_URL: "http://immich_machine_learning:3003", CONF_DB_HOST: "immich_postgres"}
    with patch("custom_components.whosthere.config_flow.discover", AsyncMock(return_value=found)):
        r = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    defaults = {str(k): k.default() for k in r["data_schema"].schema if callable(k.default)}
    assert defaults[CONF_ML_URL] == found[CONF_ML_URL] and defaults[CONF_DB_HOST] == found[CONF_DB_HOST]


REAL_DISCOVER = config_flow.discover  # bound before the autouse stub


async def test_discover_prefers_the_first_that_answers(hass: HomeAssistant) -> None:
    async def ping(self):
        return self._url != "http://immich-machine-learning:3003"

    async def port_open(host, port):
        return host == "localhost"

    with patch(f"{ML}.ping", ping), patch.object(config_flow, "_port_open", port_open):
        found = await REAL_DISCOVER(hass)
    assert found == {
        CONF_ML_URL: "http://immich_machine_learning:3003",
        CONF_DB_HOST: "localhost",
    }


@pytest.mark.parametrize(
    ("ml", "api"),
    [
        ("http://immich-machine-learning:3003", "http://immich-server:2283"),
        ("http://immich_machine_learning:3003", "http://immich_server:2283"),
        ("http://192.168.1.5:3003/", "http://192.168.1.5:2283"),
        ("not a url", "http://immich-server:2283"),
    ],
)
def test_api_url_is_guessed_from_machine_learning(ml, api) -> None:
    assert config_flow.guess_api_url(ml) == api


@pytest.mark.parametrize(
    ("ping", "users", "error"),
    [
        (False, [], {CONF_ML_URL: "ml_unreachable"}),
        (True, ImmichAuthError("no"), {"base": "invalid_auth"}),
        (True, ImmichSchemaError("old"), {"base": "unsupported_schema"}),
        (True, [ImmichUser("u1", "Joel", "j@x", 0)], {"base": "no_people"}),
    ],
)
async def test_flow_errors(hass: HomeAssistant, ping, users, error) -> None:
    users_mock = AsyncMock(side_effect=users) if isinstance(users, Exception) else AsyncMock(return_value=users)
    with patch(f"{ML}.ping", AsyncMock(return_value=ping)), patch(f"{DB}.users", users_mock):
        r = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
        r = await hass.config_entries.flow.async_configure(r["flow_id"], SERVER_FORM)
    assert r["type"] is FlowResultType.FORM and r["errors"] == error


# ------------------------------------------------------------------ runtime


def entry_with_camera(**extra) -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        version=2,
        title="Immich (Joel)",
        unique_id="database:5432/immich/u1",
        data={CONF_BACKEND: BACKEND_IMMICH, **SERVER, CONF_OWNER: "u1", **extra},
        subentries_data=[
            ConfigSubentryData(data=CAMERA, subentry_type="camera", title="Door", unique_id="camera.door")
        ],
    )


async def test_setup_mirrors_library_and_adds_entities(hass: HomeAssistant, library) -> None:
    entry = entry_with_camera()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    rec = entry.runtime_data.backend.recognizer
    assert rec.status == "ready" and rec.gallery.names == ["Anna"]
    reg = er.async_get(hass)
    sub_id = next(iter(entry.subentries))
    people = reg.async_get_entity_id("sensor", DOMAIN, f"{sub_id}_people")
    gallery = reg.async_get_entity_id("sensor", DOMAIN, f"{entry.entry_id}_gallery")
    assert reg.async_get(people).config_subentry_id == sub_id
    assert reg.async_get(gallery).config_subentry_id is None
    assert hass.states.get(gallery).state == "1"
    assert reg.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_refresh")
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_camera_device_entities_show_the_logo(hass: HomeAssistant, library) -> None:
    from homeassistant.const import EntityCategory
    from homeassistant.helpers import device_registry as dr

    from custom_components.whosthere.const import BRAND_ICON_URL

    src = MockConfigEntry(domain="reolink")
    src.add_to_hass(hass)
    dev = dr.async_get(hass).async_get_or_create(config_entry_id=src.entry_id, identifiers={("reolink", "d1")})
    er.async_get(hass).async_get_or_create(
        "camera", "reolink", "door", suggested_object_id="door", device_id=dev.id, config_entry=src
    )
    entry = entry_with_camera()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    reg = er.async_get(hass)
    sub_id = next(iter(entry.subentries))

    def eid(domain, key, owner=sub_id):
        return reg.async_get_entity_id(domain, DOMAIN, f"{owner}_{key}")

    for domain, key in [
        ("sensor", "people"),
        ("binary_sensor", "recognizing"),
        ("switch", "enabled"),
        ("button", "recognize"),
        ("event", "face"),
    ]:
        assert reg.async_get(eid(domain, key)).device_id == dev.id
        assert hass.states.get(eid(domain, key)).attributes["entity_picture"] == BRAND_ICON_URL, key
    face = eid("image", "face_image")
    assert hass.states.get(face).attributes["entity_picture"] == BRAND_ICON_URL  # no face yet
    engine = next(iter(entry.runtime_data.engines.values()))
    engine.last_image, engine.last_image_at = b"jpeg", dt_util.utcnow()
    engine._update()
    await hass.async_block_till_done()
    assert hass.states.get(face).attributes["entity_picture"].startswith(f"/api/image_proxy/{face}")
    assert "entity_picture" not in hass.states.get(eid("sensor", "gallery", entry.entry_id)).attributes
    assert reg.async_get(eid("binary_sensor", "recognizing")).entity_category is EntityCategory.DIAGNOSTIC
    assert reg.async_get(eid("switch", "enabled")).entity_category is EntityCategory.CONFIG
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_motion_arms_and_triggers_escalate(hass: HomeAssistant, library) -> None:
    hass.states.async_set("binary_sensor.person", "off")
    hass.states.async_set("binary_sensor.motion", "off")
    hass.states.async_set("event.ring", "unknown")
    entry = entry_with_camera()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    engine = next(iter(entry.runtime_data.engines.values()))
    cap = FakeCapture.instances[-1]

    hass.states.async_set("binary_sensor.motion", "on")  # stage 1: armed, not recognising yet
    await hass.async_block_till_done()
    assert cap.connected and engine.visit is not None and engine.visit.stage == 1
    assert not engine.recognizing

    hass.states.async_set("binary_sensor.person", "on")  # stage 2, same visit
    await hass.async_block_till_done()
    assert engine.recognizing and engine.visit.trigger == "binary_sensor.motion > binary_sensor.person"
    visit = engine.visit

    hass.states.async_set("binary_sensor.person", "off")  # off edge: runs on for the grace period
    await hass.async_block_till_done()
    assert engine.visit is visit and visit.hold_until > visit.started
    engine._end_visit(engine.visit)
    assert engine.visit is None and engine.present == []

    # a pulse (doorbell ring) starts stage 2 at once and holds it for the timeout
    hass.states.async_set("event.ring", "2026-12-04T10:00:00.000+00:00", {"event_type": "ring"})
    await hass.async_block_till_done()
    assert engine.recognizing and engine.visit.trigger == "event.ring"
    assert engine.visit.hold_until - engine.visit.started >= engine.timeout - 0.1
    engine._end_visit(engine.visit)
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_adding_a_camera_reloads_with_a_new_engine(hass: HomeAssistant, library) -> None:
    entry = entry_with_camera()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    hass.states.async_set("camera.door", "idle")
    hass.states.async_set("camera.garden", "idle")
    r = await hass.config_entries.subentries.async_init(
        (entry.entry_id, "camera"), context={"source": config_entries.SOURCE_USER}
    )
    assert r["type"] is FlowResultType.FORM
    assert next(k for k in r["data_schema"].schema if str(k) == CONF_CAMERA).default() == "camera.garden"
    with pytest.raises(InvalidData):  # already set up, so not offered
        await hass.config_entries.subentries.async_configure(r["flow_id"], {CONF_CAMERA: "camera.door"})
    r = await hass.config_entries.subentries.async_configure(r["flow_id"], {CONF_CAMERA: "camera.garden"})
    assert r["step_id"] == "triggers"
    rest = {k: v for k, v in CAMERA.items() if k != CONF_CAMERA}
    r = await hass.config_entries.subentries.async_configure(r["flow_id"], rest)
    assert r["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert len(entry.runtime_data.engines) == 2
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_face_while_armed_escalates_and_shows_who_is_in_view(hass: HomeAssistant, library) -> None:
    import asyncio
    import io
    import time

    from PIL import Image

    from custom_components.whosthere.models import DetectedFace
    from custom_components.whosthere.stream import Frame

    hass.states.async_set("binary_sensor.person", "off")
    hass.states.async_set("binary_sensor.motion", "off")
    entry = entry_with_camera()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    engine = next(iter(entry.runtime_data.engines.values()))
    buf = io.BytesIO()
    Image.new("RGB", (640, 480)).save(buf, "JPEG")
    face = DetectedFace((100.0, 100.0, 220.0, 240.0), 0.95, ANNA)

    hass.states.async_set("binary_sensor.motion", "on")
    await hass.async_block_till_done()
    assert engine.visit.stage == 1
    with patch(f"{ML}.detect", AsyncMock(return_value=([face], 640, 480))):
        for n in (1, 2):  # min_frames
            engine._on_frame(Frame(buf.getvalue(), 640, 480, time.monotonic(), False))
            # recognition runs as a background task (the visit's watch loop is one too)
            for _ in range(100):
                await asyncio.sleep(0.01)
                if engine.visit.session.frames == n and not engine._inflight:
                    break
        await hass.async_block_till_done()
    # no person event: the face itself started recognition
    assert engine.recognizing and engine.visit.trigger == "binary_sensor.motion > face"
    assert engine.present == ["Anna"]
    sub_id = next(iter(entry.subentries))
    people = er.async_get(hass).async_get_entity_id("sensor", DOMAIN, f"{sub_id}_people")
    assert hass.states.get(people).state == "Anna"
    assert hass.states.get(people).attributes["people"] == ["Anna"]
    engine._end_visit(engine.visit)
    await hass.async_block_till_done()
    assert hass.states.get(people).state == "Nobody"
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_triggers_suggested_from_the_camera_device(hass: HomeAssistant) -> None:
    from homeassistant.helpers import device_registry as dr

    from custom_components.whosthere.config_flow import suggest_triggers

    src = MockConfigEntry(domain="reolink")
    src.add_to_hass(hass)
    dev = dr.async_get(hass).async_get_or_create(config_entry_id=src.entry_id, identifiers={("reolink", "d1")})
    reg = er.async_get(hass)

    def ent(domain, uid, **kw):
        return reg.async_get_or_create(domain, "reolink", uid, device_id=dev.id, config_entry=src, **kw).entity_id

    cam = ent("camera", "clear")
    person = ent("binary_sensor", "person", translation_key="person")
    visitor = ent("binary_sensor", "visitor", translation_key="visitor")
    motion = ent("binary_sensor", "motion", original_device_class="motion")
    ent("binary_sensor", "pet", translation_key="pet")
    ring = ent("event", "ring", original_device_class="doorbell")
    triggers, warm = suggest_triggers(hass, cam)
    assert triggers == sorted([person, visitor, ring]) and warm == [motion]
    assert suggest_triggers(hass, "camera.nodevice") == ([], [])


async def test_face_not_in_immich_shows_unknown_after_a_few_frames(hass: HomeAssistant, library) -> None:
    import asyncio
    import io
    import time

    from PIL import Image

    from custom_components.whosthere.models import DetectedFace
    from custom_components.whosthere.stream import Frame

    hass.states.async_set("binary_sensor.person", "off")
    entry = entry_with_camera()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    engine = next(iter(entry.runtime_data.engines.values()))
    sub_id = next(iter(entry.subentries))
    people = er.async_get(hass).async_get_entity_id("sensor", DOMAIN, f"{sub_id}_people")
    buf = io.BytesIO()
    Image.new("RGB", (640, 480)).save(buf, "JPEG")
    stranger = DetectedFace((100.0, 100.0, 220.0, 240.0), 0.95, -ANNA)  # far from everyone

    hass.states.async_set("binary_sensor.person", "on")
    await hass.async_block_till_done()
    states = []
    with patch(f"{ML}.detect", AsyncMock(return_value=([stranger], 640, 480))):
        for n in range(1, 7):
            engine._on_frame(Frame(buf.getvalue(), 640, 480, time.monotonic(), False))
            for _ in range(100):
                await asyncio.sleep(0.01)
                if engine.visit.session.frames == n and not engine._inflight:
                    break
            await asyncio.sleep(0.15)  # the visit's watch loop refreshes presence every 0.1 s
            await hass.async_block_till_done()
            states.append(hass.states.get(people).state)
    assert states[:4] == ["Nobody"] * 4  # not "Unknown" while the evidence builds up
    assert states[-1] == "Unknown" and hass.states.get(people).attributes["unknown"] == 1
    engine._end_visit(engine.visit)
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_unnamed_face_goes_to_the_door_album(hass: HomeAssistant, library) -> None:
    import asyncio
    import io
    import time

    from PIL import Image

    from custom_components.whosthere.models import DetectedFace
    from custom_components.whosthere.stream import Frame

    hass.states.async_set("binary_sensor.person", "off")
    upload = AsyncMock(return_value="asset1")
    add = AsyncMock()
    with (
        patch(f"{API}.upload", upload),
        patch(f"{API}.add_to_album", add),
        patch(f"{API}.find_album", AsyncMock(return_value="album1")),
        patch(f"{DB}.expired_door_photos", AsyncMock(return_value=[])),
    ):
        entry = entry_with_camera(**DOOR, **{CONF_DOOR: True})
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        engine = next(iter(entry.runtime_data.engines.values()))
        buf = io.BytesIO()
        Image.new("RGB", (640, 480)).save(buf, "JPEG")
        stranger = DetectedFace((100.0, 100.0, 220.0, 240.0), 0.95, -ANNA)
        hass.states.async_set("binary_sensor.person", "on")
        await hass.async_block_till_done()
        with patch(f"{ML}.detect", AsyncMock(return_value=([stranger], 640, 480))):
            for n in range(1, 5):
                engine._on_frame(Frame(buf.getvalue(), 640, 480, time.monotonic(), False))
                for _ in range(100):
                    await asyncio.sleep(0.01)
                    if engine.visit.session.frames == n and not engine._inflight:
                        break
        engine._end_visit(engine.visit)
        for _ in range(100):
            await asyncio.sleep(0.01)
            if add.await_count:
                break
        await hass.async_block_till_done()
        assert upload.await_count == 1
        _jpeg, filename, _at, archive, meta = upload.await_args.args
        assert archive is True and filename.endswith("-unknown.jpg")
        assert meta["whosthere"]["entry"] == entry.entry_id and meta["whosthere"]["kind"] == "unknown"
        assert add.await_args.args == ("album1", ["asset1"])
        assert engine.diagnostics()["door_album"]["uploaded"] == 1
        assert await hass.config_entries.async_unload(entry.entry_id)


async def test_engine_timers_run_on_the_event_loop(hass: HomeAssistant, library) -> None:
    """The keep-warm and stream-state timers touch the loop: a plain lambda would
    run them in a worker thread, which Home Assistant rejects."""
    from datetime import timedelta

    from homeassistant.util import dt as dt_util
    from pytest_homeassistant_custom_component.common import async_fire_time_changed

    from custom_components.whosthere.const import STREAM_ALWAYS

    entry = MockConfigEntry(
        domain=DOMAIN,
        version=2,
        title="Immich (Joel)",
        unique_id="database:5432/immich/u1",
        data={CONF_BACKEND: BACKEND_IMMICH, **SERVER, CONF_OWNER: "u1"},
        subentries_data=[
            ConfigSubentryData(
                data={**CAMERA, CONF_STREAM_MODE: STREAM_ALWAYS},
                subentry_type="camera",
                title="Door",
                unique_id="camera.door",
            )
        ],
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    engine = next(iter(entry.runtime_data.engines.values()))
    FakeCapture.instances[-1].stats.connects = 2  # the stream reconnected
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=250))
    await hass.async_block_till_done()
    assert engine._stream_state[1] == 2
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_warm_up_uses_a_camera_frame_until_a_face_is_known(hass: HomeAssistant, library) -> None:
    from custom_components.whosthere.const import STREAM_ALWAYS

    detect = AsyncMock(return_value=([], 640, 480))
    with patch.object(FakeCapture, "snapshot", AsyncMock(return_value=b"frame")), patch(f"{ML}.detect", detect):
        entry = MockConfigEntry(
            domain=DOMAIN,
            version=2,
            title="Immich (Joel)",
            unique_id="database:5432/immich/u1",
            data={CONF_BACKEND: BACKEND_IMMICH, **SERVER, CONF_OWNER: "u1"},
            subentries_data=[
                ConfigSubentryData(
                    data={**CAMERA, CONF_STREAM_MODE: STREAM_ALWAYS},
                    subentry_type="camera",
                    title="Door",
                    unique_id="camera.door",
                )
            ],
        )
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=True)
        assert not entry.runtime_data.backend.recognizer.has_warm_face
        assert detect.await_args.args[0] == b"frame"  # Instant mode warmed up at start
        assert await hass.config_entries.async_unload(entry.entry_id)


async def test_frame_encoded_while_busy_is_sent_when_the_backend_returns(hass: HomeAssistant, library) -> None:
    import asyncio
    import io
    import time

    from PIL import Image

    from custom_components.whosthere.stream import Frame

    hass.states.async_set("binary_sensor.person", "off")
    entry = entry_with_camera()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    engine = next(iter(entry.runtime_data.engines.values()))
    buf = io.BytesIO()
    Image.new("RGB", (64, 48)).save(buf, "JPEG")
    release = asyncio.Event()
    seen: list[bytes] = []

    async def slow_detect(jpeg, timeout=20):
        seen.append(jpeg)
        if len(seen) == 1:
            await release.wait()
        return [], 64, 48

    hass.states.async_set("binary_sensor.person", "on")
    await hass.async_block_till_done()
    with patch(f"{ML}.detect", side_effect=slow_detect):
        engine._on_frame(Frame(b"one", 64, 48, time.monotonic(), False))
        await asyncio.sleep(0.01)
        engine._on_frame(Frame(b"two", 64, 48, time.monotonic(), False))
        engine._on_frame(Frame(b"three", 64, 48, time.monotonic(), False))
        await asyncio.sleep(0.01)
        assert seen == [b"one"]  # one request in flight
        release.set()
        for _ in range(50):
            await asyncio.sleep(0.01)
            if len(seen) == 2:
                break
    assert seen == [b"one", b"three"]  # sent the moment the first returned, "two" dropped
    assert FakeCapture.instances[-1].cycle > 0  # the stream learns the backend's time per frame
    engine._end_visit(engine.visit)
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_diagnostics_redact_secrets_and_cover_each_camera(hass: HomeAssistant, library) -> None:
    from custom_components.whosthere.diagnostics import async_get_config_entry_diagnostics

    entry = entry_with_camera()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    d = await async_get_config_entry_diagnostics(hass, entry)
    secrets = {k: v for k, v in d["entry"].items() if "password" in k or "key" in k}
    assert secrets and set(secrets.values()) == {"**REDACTED**"}
    assert d["library"]["people"] == 1
    (cam,) = d["cameras"].values()
    assert cam["recognizing"] is False and {"stream", "history", "rules"} <= cam.keys()
    assert d["entry"][CONF_OWNER] == "**REDACTED**"

    (engine,) = entry.runtime_data.engines.values()
    engine.history.extend({"recognized": names} for names in (["Anna"], ["Bo", "Anna"], []))
    d = await async_get_config_entry_diagnostics(hass, entry)
    (cam,) = d["cameras"].values()
    assert [v["recognized"] for v in cam["history"]] == [["person_1"], ["person_2", "person_1"], []]
    assert "Anna" not in str(d) and engine.history[0]["recognized"] == ["Anna"]
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_refused_login_stops_the_timer_and_asks_for_a_new_one(hass: HomeAssistant, library) -> None:
    entry = entry_with_camera()
    entry.add_to_hass(hass)
    refused = AsyncMock(side_effect=ImmichAuthError("database login"))
    with patch(f"{DB}.revision", refused):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=True)
        async_fire_time_changed(hass, dt_util.utcnow() + timedelta(minutes=16))
        await hass.async_block_till_done(wait_background_tasks=True)
        assert refused.call_count == 1
        (flow,) = hass.config_entries.flow.async_progress_by_handler(DOMAIN)
        assert flow["step_id"] == "reauth_confirm" and flow["context"]["source"] == "reauth"
        login = {CONF_DB_USER: "ro", CONF_DB_PASSWORD: "new"}
        with patch(f"{DB}.probe", refused):
            r = await hass.config_entries.flow.async_configure(flow["flow_id"], login)
        assert r["errors"] == {"base": "invalid_auth"}
    works = AsyncMock(return_value="r2")
    with patch(f"{DB}.probe", AsyncMock()), patch(f"{DB}.revision", works):
        r = await hass.config_entries.flow.async_configure(flow["flow_id"], login)
        assert r["type"] is FlowResultType.ABORT and r["reason"] == "reauth_successful"
        await hass.async_block_till_done(wait_background_tasks=True)
        assert entry.data[CONF_DB_PASSWORD] == "new" and entry.data[CONF_OWNER] == "u1"
        assert works.call_count == 1  # reloaded once
        async_fire_time_changed(hass, dt_util.utcnow() + timedelta(minutes=6))
        await hass.async_block_till_done(wait_background_tasks=True)
        assert works.call_count == 2  # and the timer runs again
    assert not hass.config_entries.flow.async_progress_by_handler(DOMAIN)
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_benchmark_is_for_administrators(hass: HomeAssistant, hass_read_only_user) -> None:
    from custom_components.whosthere import bench

    bench.async_register(hass)
    with pytest.raises(Unauthorized):
        await hass.services.async_call(
            DOMAIN,
            "benchmark",
            {},
            blocking=True,
            return_response=True,
            context=Context(user_id=hass_read_only_user.id),
        )
    r = await hass.services.async_call(DOMAIN, "benchmark", {"runs": 1}, blocking=True, return_response=True)
    assert r == {"error": "no camera configured"}


def test_documented_grants_cover_every_table_the_queries_read() -> None:
    from custom_components.whosthere import immich_db

    sql = " ".join(v for k, v in vars(immich_db).items() if k.isupper() and isinstance(v, str))
    tables = set(re.findall(r'\b(?:from|join) "?([a-z_]+)', sql)) - {"faces", "lit", "ranked"}
    assert {"asset_metadata", "user"} <= tables
    root = Path(immich_db.__file__).parent
    grant = re.search(r"GRANT SELECT ON(.*?)TO", (root.parents[1] / "README.md").read_text(), re.S)[1]
    texts = [grant]
    for f in ("strings.json", "translations/en.json"):
        texts += re.findall(r"SELECT on (.*?)\.\"", (root / f).read_text())
    assert len(texts) == 7
    for text in texts:
        assert set(re.findall(r"[a-z_]{4,}", text)) - {"and"} == tables
