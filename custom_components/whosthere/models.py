"""Types shared by the recognition backends and the engine. No Home Assistant imports."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np

from .gallery import Match

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels of the image sent

# runs a blocking function in a worker thread (Home Assistant's executor)
RunBlocking = Callable[..., Awaitable]


def face_size(box: Box) -> float:
    """A face's smaller side, in the box's pixels."""
    return min(box[2] - box[0], box[3] - box[1])


class BackendError(Exception):
    """A recognition backend failed (network, server, data)."""


class BackendAuthError(BackendError):
    """Credentials rejected."""


@dataclass(frozen=True, slots=True)
class DetectedFace:
    """One face from an embedder."""

    box: Box
    score: float
    embedding: np.ndarray


@dataclass(frozen=True, slots=True)
class ObservedFace:
    """One face in a frame and the closest known person (None: nobody known)."""

    box: Box
    score: float
    match: Match | None
    # the face's embedding, for averaging over a track (None: names-only backend)
    embedding: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class Observation:
    """Everything a backend saw in one frame. Boxes are in width x height pixels."""

    faces: list[ObservedFace]
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class FaceRecord:
    """One reference face of a named person, already embedded."""

    person_id: str
    name: str
    face_id: str
    embedding: np.ndarray
    door: bool = False  # uploaded by the door album (a photo taken by the camera)
