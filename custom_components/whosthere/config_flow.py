"""Setup: the face backend (Immich: its database and machine learning), then cameras as subentries."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Mapping
from typing import Any

from homeassistant.config_entries import (
    SOURCE_RECONFIGURE,
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.core import callback
from homeassistant.data_entry_flow import section
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import selector
from homeassistant.helpers.aiohttp_client import async_get_clientsession
import voluptuous as vol
from yarl import URL

from .backend import IMMICH_RULES, immich_db
from .const import (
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
    CONF_DOOR_UPLOAD,
    CONF_FPS,
    CONF_GO2RTC_PASSWORD,
    CONF_GO2RTC_URL,
    CONF_GO2RTC_USER,
    CONF_KEEP_DAYS,
    CONF_MAX_DISTANCE,
    CONF_MIN_FACE_PX,
    CONF_MIN_FACE_SCORE,
    CONF_MIN_FRAMES,
    CONF_MIN_MARGIN,
    CONF_ML_URL,
    CONF_OWNER,
    CONF_PER_HOUR,
    CONF_SESSION_TIMEOUT,
    CONF_SPEAKER,
    CONF_STREAM_MODE,
    CONF_TRIGGERS,
    CONF_UNKNOWN_DISTANCE,
    CONF_WARMUP,
    DEFAULTS,
    DOMAIN,
    DOOR_DEFAULTS,
    STREAM_MODES,
    SUBENTRY_CAMERA,
)
from .door import IMAGE_CROP, IMAGE_FRAME, KINDS_ALL, KINDS_UNDECIDED
from .immich import ImmichAuthError, ImmichError, ImmichML
from .immich_api import ImmichAPI
from .immich_db import ImmichSchemaError, ImmichUser
from .talk import Go2rtc, has_two_way_audio
from .triggers import TRIGGER_DOMAINS

SERVER_DEFAULTS = {
    CONF_ML_URL: "http://immich-machine-learning:3003",
    CONF_DB_HOST: "database",
    CONF_DB_PORT: 5432,
    CONF_DB_USER: "postgres",
    CONF_DB_NAME: "immich",
}
# Where Immich usually answers: its Compose service names, its container names
# (when Home Assistant joins Immich's network by container), then this host.
ML_CANDIDATES = (
    "http://immich-machine-learning:3003",
    "http://immich_machine_learning:3003",
    "http://localhost:3003",
)
DB_CANDIDATES = ("database", "immich_postgres", "localhost")
DISCOVERY_TIMEOUT = 2.0

SECTION_CONNECTION = "connection"  # db port, user and name: rarely changed
SECTION_OPTIONS = "options"  # door album behaviour
SECTION_TUNING = "tuning"  # recognition thresholds of a camera


def _error(e: ImmichError) -> str:
    if isinstance(e, ImmichAuthError):
        return "invalid_auth"
    if isinstance(e, ImmichSchemaError):
        return "unsupported_schema"
    return "cannot_connect"


def _server_input(user_input: dict) -> dict:
    """The server form's input, defaults filled in."""
    d = {**SERVER_DEFAULTS, **_flat(user_input)}
    d[CONF_DB_PORT] = int(d[CONF_DB_PORT])
    return d


def _password() -> selector.TextSelector:
    return selector.TextSelector(selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD))


def _flat(user_input: dict) -> dict:
    """Form input with its sections folded into one level."""
    out: dict = {}
    for k, v in user_input.items():
        if k in (SECTION_CONNECTION, SECTION_OPTIONS, SECTION_TUNING) and isinstance(v, dict):
            out |= v
        else:
            out[k] = v
    return out


async def _first(checks: list[Awaitable[bool]], values: tuple[str, ...]) -> str | None:
    """The first value, in order of preference, whose check passed."""
    results = await asyncio.gather(*checks, return_exceptions=True)
    return next((v for v, ok in zip(values, results, strict=True) if ok is True), None)


async def _port_open(host: str, port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), DISCOVERY_TIMEOUT)
    except (OSError, TimeoutError):
        return False
    writer.close()
    return True


async def discover(hass) -> dict:
    """Prefill the connection form with the Immich addresses that answer.
    Best effort: anything that does not answer in time keeps the plain default."""
    session = async_get_clientsession(hass)
    ml, db = await asyncio.gather(
        _first([ImmichML(session, u).ping() for u in ML_CANDIDATES], ML_CANDIDATES),
        _first([_port_open(h, SERVER_DEFAULTS[CONF_DB_PORT]) for h in DB_CANDIDATES], DB_CANDIDATES),
    )
    found = {CONF_ML_URL: ml, CONF_DB_HOST: db}
    return {k: v for k, v in found.items() if v}


def guess_api_url(ml_url: str) -> str:
    """The Immich server sits next to its machine learning: same host, or the
    sibling Compose service, on port 2283."""
    try:
        url = URL(ml_url)
    except ValueError:
        return DOOR_DEFAULTS[CONF_API_URL]
    if not url.host:
        return DOOR_DEFAULTS[CONF_API_URL]
    host = url.host.replace("machine-learning", "server").replace("machine_learning", "server")
    return str(URL.build(scheme=url.scheme or "http", host=host, port=2283))


def _server_schema(d: dict) -> vol.Schema:
    connection = vol.Schema(
        {
            vol.Required(CONF_DB_PORT, default=d.get(CONF_DB_PORT)): selector.NumberSelector(
                selector.NumberSelectorConfig(min=1, max=65535, mode=selector.NumberSelectorMode.BOX)
            ),
            vol.Required(CONF_DB_USER, default=d.get(CONF_DB_USER)): str,
            vol.Required(CONF_DB_NAME, default=d.get(CONF_DB_NAME)): str,
        }
    )
    return vol.Schema(
        {
            vol.Required(CONF_ML_URL, default=d.get(CONF_ML_URL)): str,
            vol.Required(CONF_DB_HOST, default=d.get(CONF_DB_HOST)): str,
            vol.Required(CONF_DB_PASSWORD, default=d.get(CONF_DB_PASSWORD, "")): _password(),
            vol.Required(SECTION_CONNECTION): section(connection, {"collapsed": True}),
        }
    )


def _door_schema(d: dict) -> vol.Schema:
    options = vol.Schema(
        {
            vol.Required(CONF_ARCHIVE, default=d[CONF_ARCHIVE]): bool,
            vol.Required(CONF_DOOR_KINDS, default=d[CONF_DOOR_KINDS]): selector.SelectSelector(
                selector.SelectSelectorConfig(options=[KINDS_ALL, KINDS_UNDECIDED], translation_key="door_kinds")
            ),
            vol.Required(CONF_DOOR_IMAGE, default=d[CONF_DOOR_IMAGE]): selector.SelectSelector(
                selector.SelectSelectorConfig(options=[IMAGE_FRAME, IMAGE_CROP], translation_key="door_image")
            ),
            vol.Required(CONF_KEEP_DAYS, default=d[CONF_KEEP_DAYS]): _num(0, 365, 1),
            vol.Required(CONF_PER_HOUR, default=d[CONF_PER_HOUR]): _num(1, 120, 1),
            vol.Required(CONF_DOOR_FACES, default=d[CONF_DOOR_FACES]): _num(0, 40, 1),
        }
    )
    return vol.Schema(
        {
            vol.Required(CONF_API_URL, default=d[CONF_API_URL]): str,
            vol.Required(CONF_API_KEY, default=d.get(CONF_API_KEY, "")): _password(),
            vol.Required(CONF_ALBUM, default=d[CONF_ALBUM]): str,
            vol.Required(SECTION_OPTIONS): section(options, {"collapsed": True}),
        }
    )


class WhosThereConfigFlow(ConfigFlow, domain=DOMAIN):
    VERSION = 2

    def __init__(self) -> None:
        self._server: dict[str, Any] = {}
        self._users: list[ImmichUser] = []
        self._data: dict[str, Any] = {}  # the entry being set up or reconfigured
        self._title = ""

    @classmethod
    @callback
    def async_get_supported_subentry_types(cls, config_entry: ConfigEntry) -> dict[str, type[ConfigSubentryFlow]]:
        return {SUBENTRY_CAMERA: CameraFlow}

    async def _check_server(self, data: dict) -> dict[str, str]:
        if not await ImmichML(async_get_clientsession(self.hass), data[CONF_ML_URL]).ping():
            return {CONF_ML_URL: "ml_unreachable"}
        try:
            self._users = [u for u in await immich_db(data).users() if u.people]
        except ImmichError as e:
            return {"base": _error(e)}
        return {} if self._users else {"base": "no_people"}

    async def async_step_user(self, user_input: dict | None = None) -> ConfigFlowResult:
        """Where Immich runs. Its usual addresses are tried first, so mostly only
        the database password is left to fill in."""
        errors: dict[str, str] = {}
        if user_input is not None:
            user_input = _server_input(user_input)
            errors = await self._check_server(user_input)
            if not errors:
                self._server = {CONF_BACKEND: BACKEND_IMMICH, **user_input}
                return await self.async_step_owner()
            d = user_input
        else:
            d = {**SERVER_DEFAULTS, **await discover(self.hass)}
        return self.async_show_form(step_id="user", data_schema=_server_schema(d), errors=errors)

    async def async_step_owner(self, user_input: dict | None = None) -> ConfigFlowResult:
        """Whose named people to recognise (Immich keeps people per user)."""
        if user_input is None and len(self._users) == 1:
            user_input = {CONF_OWNER: self._users[0].id}
        errors: dict[str, str] = {}
        if user_input is not None:
            owner = user_input[CONF_OWNER]
            try:
                await immich_db(self._server, owner).probe()
            except ImmichError as e:
                errors["base"] = _error(e)
            else:
                d = self._server
                await self.async_set_unique_id(f"{d[CONF_DB_HOST]}:{d[CONF_DB_PORT]}/{d[CONF_DB_NAME]}/{owner}")
                self._abort_if_unique_id_configured()
                user = next(u for u in self._users if u.id == owner)
                self._title = f"Immich ({user.name or user.email})"
                self._data = {**self._server, CONF_OWNER: owner}
                return await self.async_step_door()
        options = [
            selector.SelectOptionDict(value=u.id, label=f"{u.name or u.email} ({u.people})") for u in self._users
        ]
        return self.async_show_form(
            step_id="owner",
            errors=errors,
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_OWNER): selector.SelectSelector(selector.SelectSelectorConfig(options=options)),
                }
            ),
        )

    async def async_step_reconfigure(self, user_input: dict | None = None) -> ConfigFlowResult:
        """New address or password for the same library."""
        entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}
        if user_input is not None:
            user_input = _server_input(user_input)
            errors = await self._check_server(user_input)
            if not errors and not any(u.id == entry.data[CONF_OWNER] for u in self._users):
                errors = {"base": "owner_missing"}
            if not errors:
                self._data = {**entry.data, **user_input}
                return await self.async_step_door()
        d = {**entry.data, **(user_input or {})}
        return self.async_show_form(step_id="reconfigure", data_schema=_server_schema(d), errors=errors)

    async def async_step_reauth(self, entry_data: Mapping[str, Any]) -> ConfigFlowResult:
        """The database refused the login."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(self, user_input: dict | None = None) -> ConfigFlowResult:
        entry = self._get_reauth_entry()
        errors: dict[str, str] = {}
        if user_input is not None:
            data = {**entry.data, **user_input}
            try:
                await immich_db(data).probe()
            except ImmichError as e:
                errors["base"] = _error(e)
            else:
                return self._update_and_abort(entry, data, "reauth_successful")
        user = (user_input or entry.data)[CONF_DB_USER]
        schema = vol.Schema(
            {vol.Required(CONF_DB_USER, default=user): str, vol.Required(CONF_DB_PASSWORD): _password()}
        )
        return self.async_show_form(step_id="reauth_confirm", data_schema=schema, errors=errors)

    async def async_step_door(self, user_input: dict | None = None) -> ConfigFlowResult:
        """Optional: collect the faces the camera could not name in an Immich album."""
        return self.async_show_menu(step_id="door", menu_options=["door_settings", "door_off"])

    async def async_step_door_off(self, user_input: dict | None = None) -> ConfigFlowResult:
        return self._finish({**self._data, CONF_DOOR: False})

    async def async_step_door_settings(self, user_input: dict | None = None) -> ConfigFlowResult:
        """Only the server, key and album up front; how the album behaves is
        folded away with defaults that suit most homes."""
        errors: dict[str, str] = {}
        if user_input is not None:
            user_input = {**DOOR_DEFAULTS, **_flat(user_input)}
            for k in (CONF_KEEP_DAYS, CONF_PER_HOUR, CONF_DOOR_FACES):
                user_input[k] = int(user_input[k])
            user_input[CONF_ALBUM] = user_input[CONF_ALBUM].strip()
            errors = await self._check_api(user_input)
            if not errors:
                return self._finish({**self._data, **user_input, CONF_DOOR: True})
        d = {**DOOR_DEFAULTS, **self._data, **(user_input or {})}
        if CONF_API_URL not in self._data and user_input is None:
            d[CONF_API_URL] = guess_api_url(self._data[CONF_ML_URL])
        return self.async_show_form(step_id="door_settings", data_schema=_door_schema(d), errors=errors)

    async def _check_api(self, d: dict) -> dict[str, str]:
        """The server runs Immich 3, the key works, belongs to the chosen user and may read albums.
        Upload and delete cannot be tried without side effects: refused later, they raise a repair issue."""
        if not d[CONF_ALBUM]:
            return {CONF_ALBUM: "album_name"}
        api = ImmichAPI(async_get_clientsession(self.hass), d[CONF_API_URL], d[CONF_API_KEY])
        try:
            if (await api.version())[0] < 3:
                return {CONF_API_URL: "api_old"}
            if await api.user_id() != self._data[CONF_OWNER]:
                return {CONF_API_KEY: "api_wrong_user"}
            await api.find_album(d[CONF_ALBUM])
        except ImmichAuthError:
            return {CONF_API_KEY: "api_auth"}
        except ImmichError:
            return {CONF_API_URL: "api_unreachable"}
        return {}

    def _finish(self, data: dict) -> ConfigFlowResult:
        if self.source == SOURCE_RECONFIGURE:
            return self._update_and_abort(self._get_reconfigure_entry(), data, "reconfigure_successful")
        return self.async_create_entry(title=self._title, data=data)

    def _update_and_abort(self, entry: ConfigEntry, data: dict, reason: str) -> ConfigFlowResult:
        """Save and reload once. A loaded entry reloads itself when its data
        changes (its update listener); only the other cases need asking."""
        listening = bool(entry.update_listeners)
        changed = self.hass.config_entries.async_update_entry(entry, data=data)
        if not (changed and listening):
            self.hass.config_entries.async_schedule_reload(entry.entry_id)
        return self.async_abort(reason=reason)


def _num(lo: float, hi: float, step: float) -> selector.NumberSelector:
    return selector.NumberSelector(
        selector.NumberSelectorConfig(min=lo, max=hi, step=step, mode=selector.NumberSelectorMode.BOX)
    )


def suggest_triggers(hass, camera: str) -> tuple[list[str], list[str]]:
    """Triggers and warm-up sensors on the camera's own device: person, visitor
    and doorbell sensors start recognition, motion arms it."""
    reg = er.async_get(hass)
    cam = reg.async_get(camera)
    if cam is None or cam.device_id is None:
        return [], []
    triggers, warm = [], []
    for e in er.async_entries_for_device(reg, cam.device_id):
        if e.disabled_by is not None:
            continue
        dc = e.device_class or e.original_device_class or ""
        key = f"{e.translation_key or ''} {e.entity_id}".casefold()
        if e.domain == "event" and (dc == "doorbell" or "ring" in key or "doorbell" in key):
            triggers.append(e.entity_id)
        elif e.domain == "binary_sensor":
            if any(k in key for k in ("person", "visitor", "doorbell", "ring")):
                triggers.append(e.entity_id)
            elif dc == "motion" or "motion" in key:
                warm.append(e.entity_id)
    return sorted(triggers), sorted(warm)


def _camera_schema(d: dict, tuning: bool, door: bool = False, speaker: bool = False) -> vol.Schema:
    triggers = selector.EntitySelector(selector.EntitySelectorConfig(domain=TRIGGER_DOMAINS, multiple=True))
    warm = selector.EntitySelector(selector.EntitySelectorConfig(domain="binary_sensor", multiple=True))
    schema = {
        vol.Required(CONF_CAMERA, default=d.get(CONF_CAMERA, vol.UNDEFINED)): selector.EntitySelector(
            selector.EntitySelectorConfig(domain="camera")
        ),
        vol.Required(CONF_TRIGGERS, default=d.get(CONF_TRIGGERS, [])): triggers,
        vol.Optional(CONF_WARMUP, default=d.get(CONF_WARMUP, [])): warm,
        vol.Required(CONF_STREAM_MODE, default=d[CONF_STREAM_MODE]): selector.SelectSelector(
            selector.SelectSelectorConfig(options=STREAM_MODES, translation_key="stream_mode")
        ),
    }
    if door:
        schema[vol.Required(CONF_DOOR_UPLOAD, default=d[CONF_DOOR_UPLOAD])] = bool
    if speaker:
        schema[vol.Required(CONF_SPEAKER, default=d[CONF_SPEAKER])] = bool
    if tuning:
        schema[vol.Required(SECTION_TUNING)] = section(vol.Schema(_tuning_schema(d)), {"collapsed": True})
    return vol.Schema(schema)


def _tuning_schema(d: dict) -> dict:
    return {
        vol.Required(CONF_MAX_DISTANCE, default=d[CONF_MAX_DISTANCE]): _num(0.2, 0.8, 0.01),
        vol.Required(CONF_MIN_MARGIN, default=d[CONF_MIN_MARGIN]): _num(0.0, 0.3, 0.01),
        vol.Required(CONF_UNKNOWN_DISTANCE, default=d[CONF_UNKNOWN_DISTANCE]): _num(0.4, 1.0, 0.01),
        vol.Required(CONF_MIN_FRAMES, default=d[CONF_MIN_FRAMES]): _num(1, 10, 1),
        vol.Required(CONF_SESSION_TIMEOUT, default=d[CONF_SESSION_TIMEOUT]): _num(3, 30, 1),
        vol.Required(CONF_FPS, default=d[CONF_FPS]): _num(1, 10, 0.5),
        vol.Required(CONF_MIN_FACE_PX, default=d[CONF_MIN_FACE_PX]): _num(16, 300, 1),
        vol.Required(CONF_MIN_FACE_SCORE, default=d[CONF_MIN_FACE_SCORE]): _num(0.3, 0.99, 0.01),
    }


# Second streams of the same camera: low resolution, too small for faces.
_SUB_STREAM = ("fluent", "sub", "low", "snapshot", "ext")


def suggest_camera(hass, cameras: list[str]) -> str | None:
    """The camera most likely meant: one on a device with a doorbell or person
    sensor, on its main stream rather than a low-resolution second one."""

    def score(camera: str) -> tuple[int, int, str]:
        triggers, _ = suggest_triggers(hass, camera)
        sub = any(k in camera.rsplit(".", 1)[-1].split("_") for k in _SUB_STREAM)
        return (-bool(triggers), sub, camera)

    return min(cameras, key=score, default=None)


class CameraFlow(ConfigSubentryFlow):
    """Add or change one camera."""

    _data: dict[str, Any]  # the camera's options, while the speaker step is open

    def _defaults(self) -> dict:
        entry = self._get_entry()
        rt = getattr(entry, "runtime_data", None)
        rules = rt.backend.recognizer.default_rules if rt else IMMICH_RULES
        return {
            **DEFAULTS,
            CONF_MAX_DISTANCE: rules.max_distance,
            CONF_MIN_MARGIN: rules.min_margin,
            CONF_UNKNOWN_DISTANCE: rules.unknown_distance,
        }

    def _door_on(self) -> bool:
        return bool(self._get_entry().data.get(CONF_DOOR))

    def _taken(self, camera: str, own: str | None = None) -> bool:
        return any(
            s.data.get(CONF_CAMERA) == camera and s.subentry_id != own for s in self._get_entry().subentries.values()
        )

    def _title(self, camera: str) -> str:
        state = self.hass.states.get(camera)
        return state.name if state else camera

    async def async_step_user(self, user_input: dict | None = None) -> SubentryFlowResult:
        """Pick the camera; its device's sensors are suggested on the next step.
        Cameras already set up are left out of the picker."""
        if user_input is not None:
            self._camera = user_input[CONF_CAMERA]
            return await self.async_step_triggers()
        taken = [c for s in self._get_entry().subentries.values() if (c := s.data.get(CONF_CAMERA))]
        free = [c for c in self.hass.states.async_entity_ids("camera") if c not in taken]
        if not free:
            return self.async_abort(reason="no_cameras")
        schema = vol.Schema(
            {
                vol.Required(CONF_CAMERA, default=suggest_camera(self.hass, free)): selector.EntitySelector(
                    selector.EntitySelectorConfig(domain="camera", exclude_entities=taken)
                )
            }
        )
        return self.async_show_form(step_id="user", data_schema=schema)

    async def async_step_triggers(self, user_input: dict | None = None) -> SubentryFlowResult:
        camera = self._camera
        if user_input is not None:
            return await self._speaker_or_save({CONF_CAMERA: camera, **user_input})
        triggers, warm = suggest_triggers(self.hass, camera)
        d = {**self._defaults(), CONF_TRIGGERS: triggers, CONF_WARMUP: warm}
        speaker = has_two_way_audio(self.hass, camera)
        schema = _camera_schema(d, tuning=False, door=self._door_on(), speaker=speaker).schema
        schema = vol.Schema({k: v for k, v in schema.items() if str(k) != CONF_CAMERA})
        return self.async_show_form(
            step_id="triggers", data_schema=schema, description_placeholders={"camera": self._title(camera)}
        )

    async def async_step_reconfigure(self, user_input: dict | None = None) -> SubentryFlowResult:
        sub = self._get_reconfigure_subentry()
        errors: dict[str, str] = {}
        if user_input is not None:
            user_input = _flat(user_input)
            for k in (CONF_MIN_FRAMES, CONF_MIN_FACE_PX):
                user_input[k] = int(user_input[k])
            if self._taken(user_input[CONF_CAMERA], sub.subentry_id):
                errors[CONF_CAMERA] = "camera_taken"
            else:
                # keep only what differs from the defaults, so better defaults
                # in a later version still reach this camera
                defaults = self._defaults()
                user_input = {
                    k: v
                    for k, v in user_input.items()
                    if k not in defaults or k == CONF_STREAM_MODE or v != defaults[k]
                }
                return await self._speaker_or_save(user_input)
        d = {**self._defaults(), **sub.data, **(user_input or {})}
        # offered for a camera with two-way audio; kept visible once on, so it can be turned off
        speaker = bool(d[CONF_SPEAKER]) or has_two_way_audio(self.hass, d[CONF_CAMERA])
        schema = _camera_schema(d, tuning=True, door=self._door_on(), speaker=speaker)
        return self.async_show_form(step_id="reconfigure", data_schema=schema, errors=errors)

    async def _speaker_or_save(self, data: dict) -> SubentryFlowResult:
        """The speaker needs a go2rtc server; without the speaker, that is all."""
        self._data = data
        return await self.async_step_speaker() if data.get(CONF_SPEAKER) else self._save(data)

    async def async_step_speaker(self, user_input: dict | None = None) -> SubentryFlowResult:
        """The go2rtc server that sends messages to the camera's speaker."""
        errors: dict[str, str] = {}
        if user_input is not None:
            server = Go2rtc.from_options(user_input)
            error = await server.check(self.hass) if server else "go2rtc_url"
            if error is None:
                return self._save({**self._data, **user_input})
            errors["base"] = error
        saved = self._get_reconfigure_subentry().data if self.source == SOURCE_RECONFIGURE else {}
        schema = vol.Schema(
            {
                vol.Required(CONF_GO2RTC_URL): str,
                vol.Optional(CONF_GO2RTC_USER): str,
                vol.Optional(CONF_GO2RTC_PASSWORD): _password(),
            }
        )
        schema = self.add_suggested_values_to_schema(schema, saved if user_input is None else user_input)
        return self.async_show_form(step_id="speaker", data_schema=schema, errors=errors)

    def _save(self, data: dict) -> SubentryFlowResult:
        camera = data[CONF_CAMERA]
        title = self._title(camera)
        if self.source == SOURCE_RECONFIGURE:
            return self.async_update_and_abort(
                self._get_entry(), self._get_reconfigure_subentry(), data=data, title=title, unique_id=camera
            )
        return self.async_create_entry(title=title, data=data, unique_id=camera)
