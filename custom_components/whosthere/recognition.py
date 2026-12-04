"""Recognition backends behind one interface. No Home Assistant imports.

The engine only calls `Recognizer.recognize(jpeg)` and gets every face with its
box, detection score and closest known person. How faces are detected and
whom they are compared with is the backend's business.

`EmbeddingRecognizer` is the shape for embedding models: an `Embedder` turns
a frame into face embeddings, a `GallerySource` supplies already-embedded
reference faces of named people, and matching happens locally in a `Gallery`.
A backend that keeps its own face library and returns names instead would
implement `Recognizer` directly, and must return two candidates per face so a
margin can be computed.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
import logging
import math
import os
import time
from typing import Protocol

import numpy as np

from .decision import Rules
from .gallery import Gallery, Match
from .imaging import crop_face
from .models import BackendError, DetectedFace, FaceRecord, Observation, ObservedFace

_LOGGER = logging.getLogger(__name__)

RunBlocking = Callable[..., Awaitable]

WARMUP_EVERY_S = 120  # Immich unloads models after MACHINE_LEARNING_MODEL_TTL (300 s)
WARM_CROP_MAX_AGE_S = 7 * 24 * 3600


class Recognizer(Protocol):
    """What the engine and the entities use."""

    default_rules: Rules  # distances mean different things for different models
    concurrency: int  # requests in flight per camera
    status: str  # loading / updating / ready / empty / error
    last_error: str | None
    last_exception: BackendError | None
    checked_at: float | None  # wall time of the last successful look at the library
    gallery: Gallery

    async def recognize(self, jpeg: bytes) -> Observation: ...
    def match(self, embedding: np.ndarray) -> Match | None: ...  # None: names-only backend
    async def warmup(self, fallback: bytes | None = None) -> None: ...
    @property
    def has_warm_face(self) -> bool: ...
    async def refresh(self, force: bool = False) -> bool: ...


class Embedder(Protocol):
    model_id: str

    def set_model(self, model: str) -> None: ...
    async def detect(self, jpeg: bytes, timeout: float = 20) -> tuple[list[DetectedFace], int, int]: ...


class GallerySource(Protocol):
    """Named people's reference faces, embedded by the source's own model."""

    async def model(self) -> str: ...
    async def revision(self) -> str: ...  # cheap; changes when people or faces change
    async def faces(self) -> list[FaceRecord]: ...


class EmbeddingRecognizer:
    """Local matching against a gallery mirrored from a GallerySource."""

    def __init__(
        self,
        embedder: Embedder,
        source: GallerySource,
        run_blocking: RunBlocking,
        gallery_path: str,
        warm_path: str,
        default_rules: Rules,
        concurrency: int = 2,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.embedder = embedder
        self.source = source
        self.default_rules = default_rules
        self.concurrency = concurrency
        self.gallery = Gallery()
        self.status = "loading"
        self.last_error: str | None = None
        self.last_exception: BackendError | None = None
        self.checked_at: float | None = None
        self._run = run_blocking
        self._gallery_path = gallery_path
        self._warm_path = warm_path
        self._warm_jpeg: bytes | None = None
        self._warm_at = 0.0  # wall time the warm crop was taken
        self._last_warm = -math.inf
        self._revision: str | None = None
        self._refreshing = False
        self._on_change = on_change or (lambda: None)

    # ------------------------------------------------------------ gallery

    async def load(self) -> None:
        """The last mirror from disk, so recognition works before the source answers."""
        self.gallery = await self._run(Gallery.load, self._gallery_path)
        if self.gallery.model_id:
            self.embedder.set_model(self.gallery.model_id)
        self._warm_jpeg, self._warm_at = await self._run(_read, self._warm_path)
        self.status = "ready" if self.gallery.person_count else "empty"
        self._on_change()

    async def refresh(self, force: bool = False) -> bool:
        """Mirror the source again if it changed. Returns True when the gallery was replaced.
        On failure the current gallery stays in use."""
        if self._refreshing:
            return False
        self._refreshing = True
        try:
            revision = await self.source.revision()
            self.checked_at = time.time()
            if revision == self._revision and not force and self.gallery.model_id:
                if self.last_error:
                    self.last_error = self.last_exception = None
                    self._set_status()
                return False
            self.status = "updating"
            self._on_change()
            model = await self.source.model()
            faces = await self.source.faces()
            gallery, dropped = await self._run(Gallery.from_faces, faces, model)
            gallery.synced_at = time.time()
        except BackendError as e:
            self.last_error, self.last_exception = str(e), e
            self._set_status()
            _LOGGER.warning("face library not updated: %s", e)
            return False
        finally:
            self._refreshing = False
        try:
            await self._run(gallery.save, self._gallery_path)
        except OSError as e:  # the copy in memory still works; the next start pulls again
            _LOGGER.warning("cannot save the face library copy: %s", e)
        for name, n in dropped.items():
            _LOGGER.info("%s: %d faces dropped as outliers (check the tags in Immich)", name, n)
        if model != self.embedder.model_id:
            _LOGGER.info("face model is now %s", model)
            self.embedder.set_model(model)
        self.gallery, self._revision = gallery, revision
        self.last_error = self.last_exception = None
        self._set_status()
        _LOGGER.debug("face library: %d names, %d faces", gallery.person_count, gallery.face_count)
        return True

    def _set_status(self) -> None:
        if self.last_error and not self.gallery.person_count:
            self.status = "error"
        else:
            self.status = "ready" if self.gallery.person_count else "empty"
        self._on_change()

    # ------------------------------------------------------------ frames

    def match(self, embedding: np.ndarray) -> Match | None:
        """Closest person for any embedding of this model (a track's mean)."""
        return self.gallery.match(embedding)

    async def recognize(self, jpeg: bytes) -> Observation:
        faces, w, h = await self.embedder.detect(jpeg)
        gallery = self.gallery
        out = [ObservedFace(f.box, f.score, gallery.match(f.embedding), f.embedding) for f in faces]
        if out and time.time() - self._warm_at > WARM_CROP_MAX_AGE_S:
            await self._keep_warm_crop(jpeg, out, w, h)
        return Observation(out, w, h)

    async def _keep_warm_crop(self, jpeg: bytes, faces: list[ObservedFace], w: int, h: int) -> None:
        """Keep one recognised face to load the models with later. Only a known
        face is kept, never a stranger's."""
        r = self.default_rules
        known = [f for f in faces if f.match and f.match.distance <= r.max_distance and f.match.margin >= r.min_margin]
        if not known:
            return
        best = max(known, key=lambda f: f.box[2] - f.box[0])
        crop = await self._run(crop_face, jpeg, best.box, w, h, 0.4)
        if crop:
            self._warm_jpeg, self._warm_at = crop, time.time()
            await self._run(_write, self._warm_path, crop)

    @property
    def has_warm_face(self) -> bool:
        return self._warm_jpeg is not None

    async def warmup(self, fallback: bytes | None = None) -> None:
        """Load the face models before they are needed: a real face loads both
        detection and recognition. Until a face has been recognised there is
        none, so `fallback` (a camera frame) at least loads detection.
        Rate limited."""
        now = time.monotonic()
        image = self._warm_jpeg or fallback
        if now - self._last_warm < WARMUP_EVERY_S or not image:
            return
        self._last_warm = now
        try:
            await self.embedder.detect(image, timeout=30)
        except BackendError as e:
            _LOGGER.debug("warm-up failed: %s", e)
            self._last_warm = -math.inf


def _read(path: str) -> tuple[bytes | None, float]:
    try:
        with open(path, "rb") as fh:
            return fh.read(), os.path.getmtime(path)
    except OSError:
        return None, 0.0


def _write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
