"""Door album: faces the camera could not name go to an Immich album. No Home Assistant imports.

Naming one in Immich adds it to the face library at the next check, so the
library learns the door's own lens, light and angles. Uploads are archived by
default (kept out of the timeline), tagged with asset metadata so the library
and the retention find them whatever album they are in, and unnamed ones go
to Immich's trash after `keep_days`. See docs/door-album.md.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
import logging
import time

from .imaging import crop_face
from .immich import ImmichAuthError, ImmichError
from .immich_api import ImmichAPI, ImmichNotFound
from .immich_db import DOOR_KEY, ImmichDB
from .models import Box

_LOGGER = logging.getLogger(__name__)

KIND_UNDECIDED = "undecided"  # close to someone, not close enough to name
KIND_UNKNOWN = "unknown"  # nobody in the library is close
KINDS_ALL = "all"
KINDS_UNDECIDED = "undecided"
IMAGE_CROP = "crop"
IMAGE_FRAME = "frame"

QUEUE_MAX = 20
RETRY_DELAYS_S = (5, 30, 120)
CROP_PAD = 1.0  # face width on each side: the crop is about three faces wide
CROP_MAX = 1440  # Immich's preview size: larger would be scaled down there anyway


@dataclass(frozen=True, slots=True)
class DoorSettings:
    album: str = "Who is there?"
    archive: bool = True
    kinds: str = KINDS_ALL
    image: str = IMAGE_FRAME
    keep_days: int = 7  # 0: keep
    per_hour: int = 20  # per camera


@dataclass(slots=True)
class DoorFace:
    """One face to upload: the frame it was best seen in."""

    camera: str
    kind: str
    distance: float | None  # to the closest person (None: empty library)
    jpeg: bytes
    box: Box
    width: int
    height: int
    at: datetime  # when it was seen (local time)


RunBlocking = Callable[..., Awaitable]


class DoorAlbum:
    def __init__(
        self,
        api: ImmichAPI,
        db: ImmichDB,
        entry_id: str,
        settings: DoorSettings,
        run_blocking: RunBlocking,
        on_auth_error: Callable[[str], None] = lambda _e: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.api = api
        self.db = db
        self.entry_id = entry_id
        self.settings = settings
        self._run = run_blocking
        self._on_auth_error = on_auth_error
        self._clock = clock
        self._queue: asyncio.Queue[DoorFace] = asyncio.Queue(QUEUE_MAX)
        self._album_id: str | None = None
        self._sent: dict[str, deque[float]] = {}  # camera -> upload times within the hour
        self._task: asyncio.Task | None = None
        self.uploaded = 0
        self.dropped = 0
        self.limited = 0
        self.expired = 0
        self.last_error: str | None = None
        self.auth_error: str | None = None

    def wants(self, kind: str) -> bool:
        return self.settings.kinds == KINDS_ALL or kind == KIND_UNDECIDED

    def submit(self, face: DoorFace) -> bool:
        """Queue one face; False when it is not wanted, over the hourly limit or the queue is full."""
        if not self.wants(face.kind) or self.auth_error:
            return False
        sent = self._sent.setdefault(face.camera, deque())
        now = self._clock()
        while sent and now - sent[0] > 3600:
            sent.popleft()
        if len(sent) >= self.settings.per_hour:
            self.limited += 1
            return False
        try:
            self._queue.put_nowait(face)
        except asyncio.QueueFull:
            self.dropped += 1
            return False
        sent.append(now)
        return True

    # ------------------------------------------------------------ worker

    def start(self, create_task: Callable[[Awaitable], asyncio.Task]) -> None:
        if self._task is None:
            self._task = create_task(self._work())

    def stop(self) -> None:
        if self._task:
            self._task.cancel()
            self._task = None

    async def _work(self) -> None:
        while True:
            face = await self._queue.get()
            try:
                await self._send(face)
            except asyncio.CancelledError:
                raise
            except Exception:  # one bad face must not stop the album for good
                self.dropped += 1
                self.last_error = "unexpected error, see the log"
                _LOGGER.exception("door album: upload failed")
            finally:
                self._queue.task_done()

    async def _send(self, face: DoorFace) -> None:
        jpeg = face.jpeg
        if self.settings.image == IMAGE_CROP:
            jpeg = await self._run(crop_face, face.jpeg, face.box, face.width, face.height, CROP_PAD, CROP_MAX)
            if not jpeg:
                return
        for delay in (*RETRY_DELAYS_S, None):
            try:
                await self.upload(face, jpeg)
            except ImmichAuthError as e:
                self._auth_failed(str(e))
                return
            except ImmichError as e:
                self.last_error = str(e)
                if delay is None:
                    self.dropped += 1
                    _LOGGER.warning("door album: upload dropped: %s", e)
                    return
                _LOGGER.debug("door album: upload failed, retry in %d s: %s", delay, e)
                await asyncio.sleep(delay)
            else:
                self.uploaded += 1
                self.last_error = None
                return

    async def upload(self, face: DoorFace, jpeg: bytes) -> str:
        stamp = face.at.strftime("%Y%m%d-%H%M%S")
        meta = {
            "entry": self.entry_id,
            "camera": face.camera,
            "kind": face.kind,
            "distance": None if face.distance is None else round(face.distance, 3),
        }
        asset = await self.api.upload(
            jpeg, f"whosthere-{stamp}-{face.kind}.jpg", face.at, self.settings.archive, {DOOR_KEY: meta}
        )
        try:
            await self.api.add_to_album(await self._album(), [asset])
        except ImmichNotFound:  # deleted in Immich since: find or create it again
            self._album_id = None
            await self.api.add_to_album(await self._album(), [asset])
        return asset

    async def _album(self) -> str:
        if self._album_id is None:
            name = self.settings.album
            self._album_id = await self.api.find_album(name) or await self.api.create_album(name)
        return self._album_id

    def _auth_failed(self, error: str) -> None:
        self.auth_error = self.last_error = error
        _LOGGER.warning("door album paused, the Immich API key was refused: %s", error)
        self._on_auth_error(error)

    # ------------------------------------------------------------ retention

    async def expire(self) -> int:
        """Unnamed uploads older than keep_days to Immich's trash. Returns how many."""
        if not self.settings.keep_days:
            return 0
        try:
            ids = await self.db.expired_door_photos(self.entry_id, self.settings.keep_days)
            if ids:
                await self.api.delete(ids)
        except ImmichAuthError as e:
            self._auth_failed(str(e))
            return 0
        except ImmichError as e:
            self.last_error = str(e)
            _LOGGER.warning("door album: expiry failed: %s", e)
            return 0
        self.expired += len(ids)
        if ids:
            _LOGGER.info("door album: %d unnamed photos moved to Immich's trash", len(ids))
        return len(ids)

    def diagnostics(self) -> dict:
        s = self.settings
        return {
            "album": s.album,
            "archive": s.archive,
            "kinds": s.kinds,
            "image": s.image,
            "keep_days": s.keep_days,
            "per_hour": s.per_hour,
            "queued": self._queue.qsize(),
            "uploaded": self.uploaded,
            "dropped": self.dropped,
            "over_hourly_limit": self.limited,
            "expired": self.expired,
            "last_error": self.last_error,
            "paused": bool(self.auth_error),
        }
