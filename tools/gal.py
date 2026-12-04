"""Stand-alone gallery for the replay tools: reads a saved gallery snapshot
(v1 or v2 .npz) and matches per name, like the integration. Kept separate so
benchmarks do not break when the integration's gallery format changes."""

from __future__ import annotations

import json

import numpy as np


def _norm(v):
    v = np.asarray(v, np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Gal:
    def __init__(self, people: list[tuple[str, str, list[str], np.ndarray]], color_only: bool = False) -> None:
        names, mats, owner, self.pids = [], [], [], []
        for pid, name, fids, emb in people:
            if color_only:
                keep = [i for i, f in enumerate(fids) if not f.endswith(":g")]
                emb = emb[keep]
            if not len(emb):
                continue
            k = " ".join(name.split()).casefold()
            if k not in [" ".join(n.split()).casefold() for n in names]:
                names.append(name)
            idx = [" ".join(n.split()).casefold() for n in names].index(k)
            mats.append(emb)
            owner.append(np.full(len(emb), idx))
            self.pids += [pid] * len(emb)
        self.names = names
        self.m = _norm(np.concatenate(mats))
        self.owner = np.concatenate(owner)

    @classmethod
    def load(cls, path: str, color_only: bool = False) -> Gal:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            people = [
                (p["id"], p["name"], list(p.get("faces", [])), z[f"e{i}"].astype(np.float32).reshape(-1, 512))
                for i, p in enumerate(meta["people"])
            ]
        return cls(people, color_only)

    def best(self, emb) -> np.ndarray:
        d = 1.0 - self.m @ _norm(emb)
        b = np.full(len(self.names), np.inf, np.float32)
        np.minimum.at(b, self.owner, d)
        return b

    def match(self, emb):
        """(person id, name, distance, margin) of the closest name."""
        d = 1.0 - self.m @ _norm(emb)
        b = np.full(len(self.names), np.inf, np.float32)
        np.minimum.at(b, self.owner, d)
        o = np.argsort(b)
        first = int(o[0])
        second = float(b[o[1]]) if len(o) > 1 else float("inf")
        face = int(np.argmin(np.where(self.owner == first, d, np.inf)))
        return self.pids[face], self.names[first], float(b[first]), second - float(b[first])
