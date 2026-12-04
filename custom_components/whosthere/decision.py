"""Turn per-frame face matches into decisions. Pure Python, unit tested.

Several people can be at the door. Faces are followed across frames (a track
per face, by box overlap), and each track votes on its own. A name is decided
when one track's votes for it lead its votes for any other name by `min_frames`
(no conflict: `min_frames` agreeing frames; a face that flips between names needs
correspondingly more). One name is never given to two faces in the same frame.

A very close match (`fast_distance`, `fast_margin`) is decided on its first
frame: it saves one ML round trip, and at that distance a second frame adds
little. Presence: a decided track counts as in view while it was seen within
`hold` seconds; a name that comes back on a new track is in view again without
a second "recognized" result.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .gallery import Match

Box = tuple[float, float, float, float]

TRACK_GAP_S = 2.0  # a face not seen for this long starts a new track


@dataclass(frozen=True, slots=True)
class Rules:
    max_distance: float
    min_margin: float
    min_frames: int
    # decide on the first frame when this close and this far ahead (None: off).
    # Model-specific, like max_distance.
    fast_distance: float | None = None
    fast_margin: float = 0.15
    # decide on the mean of a track's last `track_window` embeddings instead of
    # per-frame votes (needs embeddings and a matcher); min_frames is then the
    # number of sightings in the mean
    track_mean: bool = False
    track_window: int = 8
    # a face counts as unknown (not anyone in the library) only when its closest
    # person is further than this; between max_distance and this it is undecided
    unknown_distance: float = 1.0


def _iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _dist(a: Box, b: Box) -> float:
    dx = (a[0] + a[2] - b[0] - b[2]) / 2
    dy = (a[1] + a[3] - b[1] - b[3]) / 2
    return (dx * dx + dy * dy) ** 0.5


def _near(a: Box, b: Box) -> bool:
    """Same face in the next frame: overlapping, or centre moved less than a face
    width. Boxes are in fractions of the frame, so a face width is small: two
    people side by side are never "near" each other."""
    if _iou(a, b) >= 0.2:
        return True
    return _dist(a, b) < max(a[2] - a[0], b[2] - b[0])


@dataclass
class Track:
    box: Box
    names: Counter = field(default_factory=Counter)
    seen: int = 0
    last_frame: int = 0
    last_at: float = 0.0  # caller's clock (monotonic seconds)
    first_at: float | None = None
    best: dict[str, Match] = field(default_factory=dict)
    decided: str | None = None
    recent: deque = field(default_factory=deque)  # last normalised embeddings (track_mean)
    last_match: Match | None = None  # the newest evidence: mean match, or this frame's
    # how close this face ever came to anyone in the photos: a face is only
    # "unknown" if it never came close, not because its last frames (turning
    # away, walking off) were poor
    closest: float = float("inf")


@dataclass
class Session:
    """One visit."""

    rules: Rules
    # embedding -> closest Match; needed for track_mean
    matcher: Callable[[np.ndarray], Match | None] | None = None
    tracks: list[Track] = field(default_factory=list)
    published: dict[str, Match] = field(default_factory=dict)
    frames: int = 0
    faces: int = 0
    # the track of each face of the last add_frame, in the same order
    frame_tracks: list[Track] = field(default_factory=list)

    def accepts(self, m: Match | None) -> bool:
        r = self.rules
        # with door faces, the ordinary photos must not say "someone else":
        # door faces alone pull strangers closer (docs/door-album.md)
        return (
            m is not None
            and m.distance <= r.max_distance
            and m.margin >= r.min_margin
            and m.by_photo <= r.unknown_distance
        )

    def add_frame(
        self,
        faces: list[tuple],
        width: float = 1.0,
        height: float = 1.0,
        at: float = 0.0,
    ) -> list[Match]:
        """Add all faces of one frame: (box, match) or (box, match, embedding),
        boxes in pixels of a width x height frame captured at `at`. Returns
        matches decided by this frame (each name once per session)."""
        self.frames += 1
        self.faces += len(faces)
        mean = self.rules.track_mean and self.matcher is not None
        used: set[int] = set()
        rows: list[tuple[Track, Match | None, int]] = []
        for face in faces:
            b, m = face[0], face[1]
            emb = face[2] if len(face) > 2 else None
            # boxes normalised, so frames of different sizes still associate
            box = (b[0] / width, b[1] / height, b[2] / width, b[3] / height)
            t = self._associate(box, used, at)
            t.box, t.seen, t.last_frame, t.last_at = box, t.seen + 1, self.frames, at
            if t.first_at is None:
                t.first_at = at
            n = 0
            if mean and emb is not None:
                v = np.asarray(emb, np.float32)
                t.recent.append(v / max(float(np.linalg.norm(v)), 1e-12))
                while len(t.recent) > self.rules.track_window:
                    t.recent.popleft()
                n = len(t.recent)
                m = self.matcher(np.mean(t.recent, axis=0))
            t.last_match = m
            if m is not None:
                t.closest = min(t.closest, m.nearest_by_photo)
            rows.append((t, m, n))
        self.frame_tracks = [t for t, _, _ in rows]
        # one name per frame: if two faces match the same name, keep the closer
        accepted: dict[str, float] = {}
        for _, m, _ in rows:
            if self.accepts(m):
                accepted[m.name] = min(accepted.get(m.name, 9.0), m.distance)
        decided: list[Match] = []
        for t, m, n in rows:
            if not (self.accepts(m) and accepted.get(m.name) == m.distance):
                continue
            t.names[m.name] += 1
            if n:
                t.best[m.name] = m  # the mean's match is the current evidence
            elif m.name not in t.best or m.distance < t.best[m.name].distance:
                t.best[m.name] = m
            got = self._decide(t, m.name, m, n)
            if got:
                decided.append(got)
        return decided

    def _associate(self, box: Box, used: set[int], at: float) -> Track:
        """The track this face continues: near it, seen within TRACK_GAP_S, the
        most overlapping and then the closest. Otherwise a new track."""
        best, score = None, None
        for i, t in enumerate(self.tracks):
            if i in used or (t.seen and at - t.last_at > TRACK_GAP_S) or not _near(t.box, box):
                continue
            s = (_iou(t.box, box), -_dist(t.box, box))
            if score is None or s > score:
                best, score = i, s
        if best is None:
            self.tracks.append(Track(box))
            best = len(self.tracks) - 1
        used.add(best)
        return self.tracks[best]

    def _decide(self, t: Track, name: str, m: Match, n: int = 0) -> Match | None:
        """n > 0: m is the match of the track's mean over n sightings."""
        if t.decided:
            return None
        r = self.rules
        mine = t.names[name]
        others = max((c for x, c in t.names.items() if x != name), default=0)
        fast = (
            r.fast_distance is not None
            and (n == 1 if n else others == 0)
            and m.distance <= r.fast_distance
            and m.margin >= r.fast_margin
        )
        enough = n >= r.min_frames if n else mine - others >= r.min_frames
        if not fast and not enough:
            return None
        if name in self.published:
            # back on a new track (left and returned): in view again, no new result
            t.decided = name
            return None
        t.decided = name
        self.published[name] = t.best[name]
        return t.best[name]

    @property
    def unknown_faces(self) -> int:
        """Faces followed for at least min_frames frames, never decided, and
        clearly nobody in the library (beyond unknown_distance)."""
        r = self.rules
        return sum(
            1
            for t in self.tracks
            if not t.decided
            and t.seen >= r.min_frames
            and (r.unknown_distance >= 1.0 or t.closest > r.unknown_distance)
        )

    def present(self, at: float, hold: float) -> list[str]:
        """Names whose face was seen within `hold` seconds before `at`."""
        return sorted({t.decided for t in self.tracks if t.decided and at - t.last_at <= hold})

    def undecided_in_view(self, at: float, hold: float) -> bool:
        """A face seen within `hold` seconds that has no name yet (worth sampling fast)."""
        return any(not t.decided and at - t.last_at <= hold for t in self.tracks)

    def unknown_in_view(self, at: float, hold: float, min_seen: int = 5) -> int:
        """Faces seen within `hold` seconds that stayed without a name for
        `min_seen` sightings (sooner would flash a known person as unknown
        while their evidence builds up)."""
        r = self.rules
        return sum(
            1
            for t in self.tracks
            if not t.decided
            and at - t.last_at <= hold
            and t.seen >= max(min_seen, r.min_frames)
            and (r.unknown_distance >= 1.0 or t.closest > r.unknown_distance)
        )

    def settled(self, window: int = 3) -> bool:
        """Something was decided and every face of the last `window` frames is decided."""
        if not self.published:
            return False
        recent = [t for t in self.tracks if self.frames - t.last_frame < window]
        return all(t.decided for t in recent)
