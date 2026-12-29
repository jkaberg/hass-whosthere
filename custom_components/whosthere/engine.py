"""Runtime: one engine per camera.

The engine owns the visit: triggers (TriggerWatcher) start it, frames come
from a Capture, faces and matches from the backend's Recognizer, and
decision.Session turns them into names. Everything here runs on Home
Assistant's event loop and only awaits I/O; video work happens in the
capture's thread, image crops in the executor.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
import contextlib
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
import logging
import math
import time

from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.util import dt as dt_util

from .backend import Backend
from .capture import Capture, HACapture
from .const import (
    CONF_CAMERA,
    CONF_DOOR_UPLOAD,
    CONF_FPS,
    CONF_MAX_DISTANCE,
    CONF_MIN_FACE_PX,
    CONF_MIN_FACE_SCORE,
    CONF_MIN_FRAMES,
    CONF_MIN_MARGIN,
    CONF_SESSION_TIMEOUT,
    CONF_SPEAKER,
    CONF_STREAM_MODE,
    CONF_TRIGGERS,
    CONF_UNKNOWN_DISTANCE,
    CONF_WARMUP,
    DEFAULTS,
    DOMAIN,
    EVENT_RECOGNIZED,
    EVENT_UNKNOWN,
    HISTORY,
    MAX_FRAME_WIDTH,
    SIGNAL_UPDATE,
    STREAM_ALWAYS,
    STREAM_LINGER_S,
    STREAM_MOTION,
)
from .decision import Session, Track
from .door import KIND_UNDECIDED, KIND_UNKNOWN, DoorFace, Shot
from .imaging import crop_face
from .models import BackendError, face_size
from .stream import Frame
from .talk import Go2rtc
from .triggers import ROLE_VISIT, ROLE_WARMUP, TriggerWatcher, is_pulse

_LOGGER = logging.getLogger(__name__)

SNAPSHOT_FALLBACK_S = 2.5  # no stream frame this long after a trigger: use snapshots
ARM_FPS = 2.0  # stage 1 (motion): look for faces at this rate (1 missed a face on the holdout)
SLOW_FPS = 1.0  # stage 2 when every face in view has a name: keep presence fresh
FACE_GRACE_S = 3.0  # stage 2 lasts this long after the last trigger or face
PRESENCE_HOLD_S = 3.0  # a name stays "in view" this long after its face was last seen
MAX_VISIT_S = 300.0  # a trigger stuck on: stop after this, until it turns off and on again
DOOR_MIN_SEEN = 3  # door album: a face seen fewer times is a glimpse, not worth naming
DOOR_PER_VISIT = 3  # door album: at most this many faces of one visit, the best seen
NEXT_MAX_AGE_S = 0.5  # a frame waiting for the backend older than this is dropped
KEEP_WARM_S = 240.0  # always mode: keep the backend's models loaded (Immich unloads after 300 s)


# ============================================================== camera


@dataclass
class Result:
    kind: str  # recognized / unknown
    name: str | None
    at: datetime
    distance: float | None = None
    margin: float | None = None
    person_id: str | None = None
    latency_ms: float | None = None
    faces: int = 0
    frames: int = 0

    def attributes(self) -> dict:
        return {
            k: v
            for k, v in {
                "name": self.name,
                "distance": None if self.distance is None else round(self.distance, 3),
                "margin": None if self.margin is None or self.margin == float("inf") else round(self.margin, 3),
                "person_id": self.person_id,
                "latency_ms": None if self.latency_ms is None else round(self.latency_ms),
                "faces": self.faces,
                "frames": self.frames,
                "at": self.at.isoformat(),
            }.items()
            if v is not None
        }


@dataclass
class Visit:
    """From the first motion or trigger until nothing is left to look at.

    Stage 1 (armed): motion only, faces looked for at ARM_FPS. Stage 2
    (recognising): a visit trigger, or a usable face seen while armed; frames
    as fast as the backend takes them until every face in view has a name.
    """

    session: Session
    started: float
    trigger: str
    stage: int = 1
    stage2_at: float | None = None
    last_face_at: float = -math.inf
    hold_until: float = 0.0  # pulse triggers and triggers that went off
    frames: int = 0
    errors: int = 0
    first_result_ms: float | None = None
    unknown_crop: bytes | None = None
    first_snapshot_ms: float | None = None
    hot: bool = False
    fps: float = 0.0
    tasks: set = field(default_factory=set)
    # door album: per unnamed track, its best sighting (quality, face)
    door: dict[int, tuple[Track, DoorFace]] = field(default_factory=dict)


class Engine:
    """One camera (a camera subentry of a backend entry)."""

    def __init__(self, hass: HomeAssistant, subentry: ConfigSubentry, backend: Backend) -> None:
        self.hass = hass
        self.subentry = subentry
        self.id = subentry.subentry_id
        self.title = subentry.title
        self.backend = backend
        self.recognizer = backend.recognizer
        r = self.recognizer.default_rules
        o = {
            **DEFAULTS,
            CONF_MAX_DISTANCE: r.max_distance,
            CONF_MIN_MARGIN: r.min_margin,
            CONF_UNKNOWN_DISTANCE: r.unknown_distance,
            **subentry.data,
        }
        self.camera: str = o[CONF_CAMERA]
        self.mode: str = o[CONF_STREAM_MODE]
        self.rules = replace(
            r,
            max_distance=float(o[CONF_MAX_DISTANCE]),
            min_margin=float(o[CONF_MIN_MARGIN]),
            unknown_distance=float(o[CONF_UNKNOWN_DISTANCE]),
            min_frames=int(o[CONF_MIN_FRAMES]),
        )
        self.timeout = float(o[CONF_SESSION_TIMEOUT])
        self.fps = float(o[CONF_FPS])
        self.min_face_px = float(o[CONF_MIN_FACE_PX])
        self.min_face_score = float(o[CONF_MIN_FACE_SCORE])
        self.door = backend.door if o[CONF_DOOR_UPLOAD] else None
        self.speaker = bool(o[CONF_SPEAKER])
        self.go2rtc = Go2rtc.from_options(o)
        self.enabled = True
        self.visit: Visit | None = None
        self.last_image: bytes | None = None
        self.last_image_at: datetime | None = None
        self.history: deque[dict] = deque(maxlen=HISTORY)
        self.present: list[str] = []  # names in view right now
        self.unknown_in_view = 0  # faces in view that matched nobody
        self._unsubs: list[Callable] = []
        self._tasks: set[asyncio.Task] = set()
        self._stream_state: tuple = ()
        self._inflight = 0
        self._next: Frame | None = None  # encoded while the backend was busy
        self._cycle = 0.15  # backend seconds per frame (moving average)
        self.source: Capture = HACapture(
            hass, self.camera, self.id[:8], self._frame_from_thread, self._busy, MAX_FRAME_WIDTH
        )
        self.triggers = TriggerWatcher(hass, list(o[CONF_TRIGGERS]), list(o.get(CONF_WARMUP, [])), self._on_trigger)
        self.on_result: list[Callable[[Result], None]] = []

    # ---------------------------------------------------------- lifecycle

    async def async_start(self) -> None:
        self.source.start()
        if self.mode == STREAM_ALWAYS:
            self.source.keep_connected(float("inf"))
            # ready within one round trip at any time: models stay loaded too
            self._unsubs.append(async_track_time_interval(self.hass, self._warm_models, timedelta(seconds=KEEP_WARM_S)))
            self._warm_models()
        # the stream connects in its own thread: show it on the entities
        self._unsubs.append(async_track_time_interval(self.hass, self._stream_changed, timedelta(seconds=30)))
        self.triggers.start()

    async def async_stop(self) -> None:
        for u in self._unsubs:
            u()
        self._unsubs.clear()
        for t in list(self._tasks):
            t.cancel()
        self.triggers.stop()
        if self.visit:
            for t in list(self.visit.tasks):
                t.cancel()
        await self.source.async_stop()

    # ---------------------------------------------------------- triggers

    @callback
    def _on_trigger(self, entity_id: str, role: str, active: bool) -> None:
        now = time.monotonic()
        if not active:
            # the visit runs on while any trigger is on or faces are in view
            if self.visit:
                self.visit.hold_until = max(self.visit.hold_until, now + FACE_GRACE_S)
            return
        self._warm()
        if role == ROLE_VISIT:
            self.start_visit(entity_id)
        else:
            self._arm(entity_id)

    @callback
    def _warm(self) -> None:
        if self.mode == STREAM_MOTION:
            self.source.keep_connected(time.monotonic() + STREAM_LINGER_S)
        self._warm_models()

    @callback
    def _warm_models(self, _now=None) -> None:
        self._track(self._tasks, self._warm_up_models(), "warm-up")

    async def _warm_up_models(self) -> None:
        # until a face has been recognised the backend has no face to warm up
        # with: a camera frame still loads the detection model
        fallback = None if getattr(self.recognizer, "has_warm_face", True) else await self.source.snapshot()
        await self.recognizer.warmup(fallback)

    @callback
    def _stream_changed(self, _now=None) -> None:
        st = self.source.stats
        state = (st.connected, st.connects, st.last_error)
        if state != self._stream_state:
            self._stream_state = state
            self._update()

    @callback
    def _arm(self, trigger: str) -> None:
        """Stage 1: motion. Decode live and look for faces at a low rate."""
        if not self.enabled or self.visit:
            return
        self._begin(trigger, stage=1)

    @callback
    def start_visit(self, trigger: str = "manual") -> None:
        """Stage 2: a visit trigger (or the button)."""
        if not self.enabled:
            return
        now = time.monotonic()
        if self.visit is None:
            self._begin(trigger, stage=2)
        else:
            self._escalate(self.visit, trigger)
        if is_pulse(trigger) or "." not in trigger:  # a ring, or the button: no off edge
            self.visit.hold_until = max(self.visit.hold_until, now + self.timeout)

    @callback
    def _begin(self, trigger: str, stage: int) -> None:
        now = time.monotonic()
        session = Session(self.rules, matcher=self.recognizer.match)
        visit = self.visit = Visit(session, now, trigger, hold_until=now + FACE_GRACE_S)
        visit.hot = self.source.stats.ready
        if self.mode == STREAM_MOTION:
            self.source.keep_connected(now + STREAM_LINGER_S)
        if stage == 2:
            self._escalate(visit, trigger)
        else:
            self._set_rate(visit, ARM_FPS)
        if not self.source.stats.ready and stage == 2:
            # cold: the camera needs ~2 s for a decodable frame, a snapshot ~0.4 s
            self._spawn(visit, self._snapshot(visit))
        self._spawn(visit, self._watch(visit))
        self._update()

    @callback
    def _escalate(self, visit: Visit, trigger: str) -> None:
        if visit.stage == 2:
            return
        visit.stage, visit.stage2_at = 2, time.monotonic()
        if visit.trigger != trigger:
            visit.trigger = f"{visit.trigger} > {trigger}"
        self._set_rate(visit, self.fps)
        self._update()

    def _set_rate(self, visit: Visit, fps: float) -> None:
        if visit.fps != fps:
            visit.fps = fps
            self.source.activate(visit.started + MAX_VISIT_S + 60, fps)

    def _spawn(self, visit: Visit, coro) -> None:
        self._track(visit.tasks, coro, "visit")

    def _track(self, tasks: set, coro, name: str) -> None:
        """A background task, kept in `tasks` (cancelled on stop) until it ends."""
        task = self.hass.async_create_background_task(coro, f"{DOMAIN} {name}")
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    def _wanted(self, visit: Visit, now: float) -> bool:
        """Is there still a reason to look?"""
        if now - visit.started > MAX_VISIT_S:
            return False
        if visit.stage == 2:
            return (
                self.triggers.is_active(ROLE_VISIT) or now < visit.hold_until or now - visit.last_face_at < FACE_GRACE_S
            )
        return self.triggers.is_active(ROLE_WARMUP) or now < visit.hold_until

    async def _watch(self, visit: Visit) -> None:
        """Stage, rate, presence and the snapshot fallback for one visit."""
        snap_at = visit.started + SNAPSHOT_FALLBACK_S
        while self.visit is visit:
            now = time.monotonic()
            if not self._wanted(visit, now):
                break
            s = visit.session
            if visit.stage == 2:
                fast = s.undecided_in_view(now, 1.0) or not s.present(now, 1.0)
                self._set_rate(visit, self.fps if fast else SLOW_FPS)
                if visit.frames == 0 and now >= snap_at and self._inflight < self.recognizer.concurrency:
                    # stream not delivering: fall back to camera snapshots (slower, ~1/s)
                    snap_at = now + 1.0
                    self._spawn(visit, self._snapshot(visit))
            present = s.present(now, PRESENCE_HOLD_S)
            unknown = s.unknown_in_view(now, PRESENCE_HOLD_S)
            if present != self.present or unknown != self.unknown_in_view:
                self.present, self.unknown_in_view = present, unknown
                self._update()
            await asyncio.sleep(0.1)
        self._end_visit(visit)

    async def _snapshot(self, visit: Visit) -> None:
        jpeg = await self.source.snapshot()
        if jpeg and self.visit is visit and visit.frames == 0:
            if visit.first_snapshot_ms is None:
                visit.first_snapshot_ms = round((time.monotonic() - visit.started) * 1000)
            self._on_frame(Frame(jpeg, 0, 0, time.monotonic(), False))

    @callback
    def _end_visit(self, visit: Visit) -> None:
        if self.visit is not visit:
            return
        self.visit = None
        self.present, self.unknown_in_view = [], 0
        self.source.deactivate()
        s = visit.session
        if self.door and visit.door:
            self._send_to_door(visit)
        if visit.stage == 2 and not s.published and s.unknown_faces:
            self._publish(
                Result(
                    EVENT_UNKNOWN,
                    None,
                    dt_util.now(),
                    faces=s.unknown_faces,
                    frames=visit.frames,
                    latency_ms=(time.monotonic() - visit.started) * 1000,
                ),
                visit.unknown_crop,
            )
        if visit.stage == 2 or s.faces:
            self.history.appendleft(
                {
                    "at": dt_util.now().isoformat(),
                    "trigger": visit.trigger,
                    "frames": visit.frames,
                    "faces": s.faces,
                    "errors": visit.errors,
                    "recognized": list(s.published),
                    "unknown_faces": s.unknown_faces,
                    "first_result_ms": visit.first_result_ms,
                    "stage2_after_ms": None
                    if visit.stage2_at is None
                    else round((visit.stage2_at - visit.started) * 1000),
                    "first_frame_ms": self.source.stats.first_frame_ms,
                    "first_snapshot_ms": visit.first_snapshot_ms,
                    "hot": visit.hot,
                    "duration_ms": round((time.monotonic() - visit.started) * 1000),
                }
            )
        self._update()

    # ---------------------------------------------------------- frames

    @callback
    def _send_next(self, visit: Visit) -> None:
        frame, self._next = self._next, None
        if frame is not None and self.visit is visit and time.monotonic() - frame.captured < NEXT_MAX_AGE_S:
            self._send(visit, frame)

    def _busy(self) -> bool:
        """Called from the stream thread: reading an int is atomic."""
        return self._inflight >= self.recognizer.concurrency

    def _frame_from_thread(self, frame: Frame) -> None:
        with contextlib.suppress(RuntimeError):  # loop closed during shutdown
            self.hass.loop.call_soon_threadsafe(self._on_frame, frame)

    @callback
    def _on_frame(self, frame: Frame) -> None:
        visit = self.visit
        if visit is None:
            return
        if self._inflight >= self.recognizer.concurrency:
            # encoded while the backend works on the previous frame: send it
            # the moment that one returns (the newest one wins)
            self._next = frame
            return
        self._send(visit, frame)

    @callback
    def _send(self, visit: Visit, frame: Frame) -> None:
        visit.frames += 1
        self._inflight += 1
        self._spawn(visit, self._recognize(visit, frame))

    async def _recognize(self, visit: Visit, frame: Frame) -> None:
        sent = time.monotonic()
        try:
            obs = await self.recognizer.recognize(frame.jpeg)
        except BackendError as e:
            visit.errors += 1
            _LOGGER.debug("%s: recognition failed: %s", self.camera, e)
            return
        finally:
            self._inflight -= 1
            self._send_next(visit)
        # the stream encodes the next frame to be ready when this takes
        self._cycle = 0.7 * self._cycle + 0.3 * (time.monotonic() - sent)
        self.source.set_cycle(self._cycle)
        if self.visit is not visit:
            return
        now = time.monotonic()
        if visit.first_result_ms is None:
            visit.first_result_ms = round((now - visit.started) * 1000)
        w, h = obs.width, obs.height
        usable = [f for f in obs.faces if f.score >= self.min_face_score and face_size(f.box) >= self.min_face_px]
        if not usable:
            return
        visit.last_face_at = now
        if visit.stage == 1:
            self._escalate(visit, "face")  # a face while armed: no need to wait for the camera's person event
        found = [(f.box, f.match, f.embedding) for f in usable]
        decided = visit.session.add_frame(found, w or 1, h or 1, at=frame.captured)
        if self.door:
            self._door_candidates(visit, frame.jpeg, usable, w, h)
        if visit.unknown_crop is None and not decided and not any(visit.session.accepts(f.match) for f in usable):
            box = max(usable, key=lambda f: f.box[2] - f.box[0]).box
            visit.unknown_crop = await self.hass.async_add_executor_job(crop_face, frame.jpeg, box, w, h, 0.4)
        for m in decided:
            box = next((f.box for f in usable if f.match is not None and f.match.name == m.name), usable[0].box)
            crop = await self.hass.async_add_executor_job(crop_face, frame.jpeg, box, w, h, 0.4)
            self._publish(
                Result(
                    EVENT_RECOGNIZED,
                    m.name,
                    dt_util.now(),
                    m.distance,
                    m.margin,
                    m.person_id,
                    (time.monotonic() - visit.started) * 1000,
                    len(found),
                    visit.frames,
                ),
                crop,
            )
        if decided:
            self.present = visit.session.present(time.monotonic(), PRESENCE_HOLD_S)
            _LOGGER.debug("%s: %s", self.camera, [(m.name, round(m.distance, 3)) for m in decided])
            self._update()

    # ---------------------------------------------------------- door album

    def _door_candidates(self, visit: Visit, jpeg: bytes, usable: list, w: int, h: int) -> None:
        """Keep each unnamed track's best sightings (detection score times face
        size). Only references to the frame here; the album picks the sharpest
        later, off the recognition path."""
        now = dt_util.now()
        for f, t in zip(usable, visit.session.frame_tracks, strict=False):
            if t.decided:
                continue
            shot = Shot(jpeg, f.box, w, h, f.score * face_size(f.box), now)
            if id(t) not in visit.door:
                visit.door[id(t)] = (t, DoorFace(self.title, "", None, []))
            visit.door[id(t)][1].add(shot)

    def _send_to_door(self, visit: Visit) -> None:
        """Faces that stayed unnamed for the whole visit, best first. A face
        named later in the visit is not sent; neither is a glimpse."""
        r = self.rules
        left = sorted(
            (c for c in visit.door.values() if not c[0].decided and c[0].seen >= max(DOOR_MIN_SEEN, r.min_frames)),
            key=lambda c: -c[1].quality,
        )
        for t, face in left[:DOOR_PER_VISIT]:
            # judged on the closest the face ever came, like the unknown event:
            # someone who turned away at the end is still "undecided"
            face.kind = KIND_UNKNOWN if t.closest > r.unknown_distance else KIND_UNDECIDED
            face.distance = None if t.closest == float("inf") else t.closest
            self.door.submit(face)
        visit.door.clear()

    # ---------------------------------------------------------- output

    @callback
    def _publish(self, result: Result, crop: bytes | None) -> None:
        if crop:
            self.last_image, self.last_image_at = crop, result.at
        for cb in self.on_result:
            cb(result)
        self._update()

    @callback
    def _update(self) -> None:
        async_dispatcher_send(self.hass, SIGNAL_UPDATE.format(self.id))

    @property
    def recognizing(self) -> bool:
        """Stage 2: a visit trigger or a face. Motion alone (stage 1) does not count."""
        return self.visit is not None and self.visit.stage == 2

    def diagnostics(self) -> dict:
        st = self.source.stats
        return {
            "mode": self.mode,
            "speaker": self.speaker,
            "rules": asdict(self.rules),
            "stream": {
                "connected": st.connected,
                "connects": st.connects,
                "last_error": st.last_error,
                "decoded": st.decoded,
                "emitted": st.emitted,
                "dropped_busy": st.dropped_busy,
                "first_frame_ms": st.first_frame_ms,
                "encode_ms": st.encode_ms,
            },
            "history": list(self.history),
            "door_album": self.door.diagnostics() if self.door else None,
        }
