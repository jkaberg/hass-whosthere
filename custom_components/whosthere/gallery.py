"""Face gallery: embeddings of named people and nearest-person matching.

Pure numpy, no Home Assistant imports, so it is unit tested on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os

import numpy as np

DIM = 512


@dataclass(frozen=True, slots=True)
class Match:
    """Closest person for one face."""

    person_id: str  # backend's id of the person owning the closest gallery face
    name: str
    distance: float  # cosine distance to the name's closest gallery face
    margin: float  # next name's distance minus ours (inf when alone)
    # With door faces in the gallery (photos taken by the camera itself): the
    # distance to this name's closest ordinary photo, and to anyone's. None
    # when the gallery has no door faces (then both equal `distance`).
    photo_distance: float | None = None
    nearest_photo_distance: float | None = None
    door: bool = False  # the closest face of this name is a door face

    @property
    def by_photo(self) -> float:
        return self.distance if self.photo_distance is None else self.photo_distance

    @property
    def nearest_by_photo(self) -> float:
        return self.distance if self.nearest_photo_distance is None else self.nearest_photo_distance


def normalize(v: np.ndarray) -> np.ndarray:
    """L2-normalize rows (or one vector)."""
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


@dataclass
class PersonEntry:
    """One person in the gallery."""

    person_id: str
    name: str
    face_ids: list[str] = field(default_factory=list)
    embeddings: np.ndarray = field(default_factory=lambda: np.zeros((0, DIM), np.float32))
    door: np.ndarray | None = None  # per face: taken by the door camera (None: none are)

    def door_mask(self) -> np.ndarray:
        return np.zeros(len(self.embeddings), bool) if self.door is None else np.asarray(self.door, bool)


def name_key(name: str) -> str:
    return " ".join(name.split()).casefold()


class Gallery:
    """All people, with a flat matrix for fast matching.

    Matching is per NAME, not per backend person: Immich often keeps several
    unmerged people with the same name, and two entries of one person would
    otherwise cancel each other through the margin rule.

    `model_id` names the embedding space: a gallery is only comparable with
    faces embedded by the same model.
    """

    def __init__(self, model_id: str = "", dim: int = DIM) -> None:
        self.model_id = model_id
        self.dim = dim
        self.people: dict[str, PersonEntry] = {}
        self.synced_at: float | None = None
        self._matrix = np.zeros((0, dim), np.float32)
        self._owner = np.zeros(0, np.int32)
        self._face_person: list[str] = []
        self._order: list[str] = []  # name keys
        self._display: list[str] = []
        self._door = np.zeros(0, bool)
        self._photo_less = np.zeros(0, bool)  # per name: door faces only

    # ---------------------------------------------------------------- build

    def rebuild(self) -> None:
        """Rebuild the flat matrix after people changed."""
        keys: dict[str, int] = {}
        self._display, mats, owner, doors, self._face_person = [], [], [], [], []
        for p in self.people.values():
            if not len(p.embeddings):
                continue
            k = name_key(p.name)
            if k not in keys:
                keys[k] = len(keys)
                self._display.append(p.name)
            mats.append(p.embeddings)
            owner.append(np.full(len(p.embeddings), keys[k], np.int32))
            doors.append(p.door_mask())
            self._face_person += [p.person_id] * len(p.embeddings)
        self._order = list(keys)
        if mats:
            self._matrix = normalize(np.concatenate(mats))
            self._owner = np.concatenate(owner)
            self._door = np.concatenate(doors)
        else:
            self._matrix = np.zeros((0, self.dim), np.float32)
            self._owner = np.zeros(0, np.int32)
            self._door = np.zeros(0, bool)
        photos = np.zeros(len(self._order), np.int32)
        np.add.at(photos, self._owner[~self._door], 1)
        self._photo_less = photos == 0

    @property
    def door_face_count(self) -> int:
        return int(self._door.sum())

    @property
    def face_count(self) -> int:
        return len(self._matrix)

    @property
    def person_count(self) -> int:
        return len(self._order)

    @property
    def names(self) -> list[str]:
        return list(self._display)

    @classmethod
    def from_faces(cls, faces, model_id: str) -> tuple[Gallery, dict[str, int]]:
        """Build from reference faces (FaceRecord), pruning each person's
        outliers. Photos and door faces are pruned apart: a door face sits far
        from the centre of ordinary photos (lens, light, infrared) and would
        otherwise be dropped for exactly what makes it useful. Returns the
        gallery and the number of faces dropped per name."""
        grouped: dict[str, list] = {}
        for f in faces:
            grouped.setdefault(f.person_id, []).append(f)
        dim = len(faces[0].embedding) if faces else DIM
        g, dropped = cls(model_id, dim), {}
        for pid, fs in grouped.items():
            emb = np.stack([np.asarray(f.embedding, np.float32) for f in fs])
            door = np.array([bool(getattr(f, "door", False)) for f in fs])
            keep = np.zeros(len(fs), bool)
            for pool in (~door, door):
                if pool.any():
                    keep[pool] = prune_outliers(emb[pool])
            name = " ".join(fs[0].name.split())
            if not keep.all():
                dropped[name] = dropped.get(name, 0) + int((~keep).sum())
            g.people[pid] = PersonEntry(
                pid, name, [f.face_id for f, k in zip(fs, keep, strict=True) if k], emb[keep], door[keep]
            )
        g.rebuild()
        return g, dropped

    # ---------------------------------------------------------------- match

    def match(self, embedding: np.ndarray) -> Match | None:
        """Closest person, or None with an empty gallery."""
        if not len(self._order):
            return None
        q = normalize(embedding)
        dist = 1.0 - self._matrix @ q
        best = np.full(len(self._order), np.inf, np.float32)
        np.minimum.at(best, self._owner, dist)
        order = np.argsort(best)
        first = int(order[0])
        second = float(best[order[1]]) if len(order) > 1 else float("inf")
        face = int(np.argmin(np.where(self._owner == first, dist, np.inf)))
        d, margin = float(best[first]), second - float(best[first])
        if not self._door.any():
            return Match(self._face_person[face], self._display[first], d, margin)
        # Door faces share the door (lens, light, hats), so they pull every
        # face at the door closer, strangers included. Report how close the
        # ordinary photos are, so a name needs them to agree too. A name with
        # door faces only is judged on those.
        photo = np.full(len(self._order), np.inf, np.float32)
        np.minimum.at(photo, self._owner, np.where(self._door, np.inf, dist))
        photo = np.where(self._photo_less, best, photo)
        return Match(
            self._face_person[face],
            self._display[first],
            d,
            margin,
            float(photo[first]),
            float(photo.min()),
            bool(self._door[face]),
        )

    # ---------------------------------------------------------------- disk

    def save(self, path: str) -> None:
        """Write atomically (blocking: run in an executor)."""
        meta = {
            "version": 2,
            "model_id": self.model_id,
            "dim": self.dim,
            "synced_at": self.synced_at,
            "people": [
                {"id": p.person_id, "name": p.name, "faces": p.face_ids, "door": p.door_mask().tolist()}
                for p in self.people.values()
            ],
        }
        arrays = {f"e{i}": p.embeddings.astype(np.float16) for i, p in enumerate(self.people.values())}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> Gallery:
        """Read a saved gallery (blocking). Missing, old or broken file: empty gallery."""
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(bytes(z["meta"]).decode())
                if meta.get("version") != 2:
                    return cls()
                g = cls(meta["model_id"], int(meta["dim"]))
                g.synced_at = meta.get("synced_at")
                for i, p in enumerate(meta["people"]):
                    emb = z[f"e{i}"].astype(np.float32).reshape(-1, g.dim)
                    door = np.asarray(p.get("door") or [False] * len(emb), bool)
                    g.people[p["id"]] = PersonEntry(p["id"], p["name"], list(p["faces"]), emb, door)
        except (OSError, KeyError, ValueError):
            return cls()
        g.rebuild()
        return g


def prune_outliers(emb: np.ndarray, max_dist: float = 0.55, keep_min: int = 3) -> np.ndarray:
    """Keep faces close to the person's own centre.

    A wrongly tagged face would otherwise let a stranger who looks
    like that face match the person (matching uses the closest face).
    Returns a boolean mask.
    """
    if len(emb) <= keep_min:
        return np.ones(len(emb), bool)
    e = normalize(emb)
    c = normalize(e.mean(axis=0))
    d = 1.0 - e @ c
    keep = d <= max(max_dist, float(np.median(d)) + 0.1)
    if keep.sum() < keep_min:
        keep = np.zeros(len(emb), bool)
        keep[np.argsort(d)[:keep_min]] = True
    return keep
