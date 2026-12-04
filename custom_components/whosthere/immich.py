"""Immich machine learning: face detection and embedding of one image."""

from __future__ import annotations

import json
import uuid

import aiohttp
import numpy as np

from .imaging import crop_face  # noqa: F401  re-exported for tools/
from .models import BackendAuthError, BackendError, DetectedFace

DEFAULT_MODEL = "buffalo_l"


class ImmichError(BackendError):
    """Immich failure."""


class ImmichAuthError(ImmichError, BackendAuthError):
    """Credentials rejected."""


def parse_embedding(raw) -> np.ndarray:
    """Immich ML returns the embedding as a JSON list or as a '[..]' string."""
    if isinstance(raw, str):
        return np.array(json.loads(raw), dtype=np.float32)
    return np.asarray(raw, dtype=np.float32)


class ImmichML:
    """Immich machine-learning /predict for face detection + recognition."""

    def __init__(
        self, session: aiohttp.ClientSession, url: str, min_score: float = 0.5, model: str = DEFAULT_MODEL
    ) -> None:
        self._s = session
        self._url = url.rstrip("/")
        self._min_score = min_score
        self.set_model(model)

    @property
    def model_id(self) -> str:
        return self._model

    def set_model(self, model: str) -> None:
        """Use the face model Immich itself uses, so live faces compare with its library."""
        self._model = model
        self._entries = json.dumps(
            {
                "facial-recognition": {
                    "detection": {"modelName": model, "options": {"minScore": self._min_score}},
                    "recognition": {"modelName": model},
                }
            }
        )

    async def ping(self) -> bool:
        try:
            async with self._s.get(f"{self._url}/ping", timeout=aiohttp.ClientTimeout(total=5)) as r:
                return r.status == 200 and (await r.text()).strip() == "pong"
        except (TimeoutError, aiohttp.ClientError):
            return False

    async def faces(self, jpeg: bytes, timeout: float = 20) -> list[DetectedFace]:
        return (await self.detect(jpeg, timeout))[0]

    async def detect(self, jpeg: bytes, timeout: float = 20) -> tuple[list[DetectedFace], int, int]:
        """Faces plus the decoded image size Immich reports."""
        form = aiohttp.FormData()
        form.add_field("entries", self._entries)
        form.add_field("image", jpeg, filename=f"{uuid.uuid4().hex}.jpg", content_type="image/jpeg")
        try:
            async with self._s.post(
                f"{self._url}/predict", data=form, timeout=aiohttp.ClientTimeout(total=timeout)
            ) as r:
                if r.status >= 400:
                    raise ImmichError(f"predict: HTTP {r.status}")
                d = await r.json()
        except (TimeoutError, aiohttp.ClientError) as e:
            raise ImmichError(f"predict: {type(e).__name__}") from e
        out = []
        for f in d.get("facial-recognition", []):
            b = f["boundingBox"]
            out.append(
                DetectedFace((b["x1"], b["y1"], b["x2"], b["y2"]), float(f["score"]), parse_embedding(f["embedding"]))
            )
        return out, int(d.get("imageWidth", 0)), int(d.get("imageHeight", 0))
