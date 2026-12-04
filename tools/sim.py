"""Pipeline policies replayed over scanned clips (see replay.py).

Time is the clip's own clock. Motion and person edges are the times Home
Assistant saw them, so the camera's push delay is included. A frame sent at
time t is the newest scanned frame at or before t (the scan grid is 0.1 s; the
live stream lag is the same for every policy and is left out). Each request
costs that frame's encode time plus its measured ML time, slowed by
CONTENTION when another request is in flight on the same CPU.

Faces are matched against a gallery snapshot (gal.py) with the integration's
own decision.Session, so a policy includes its decision rules.

Metrics per policy, over all clips:
  latency   earliest possible decision (every frame, no ML delay) -> name
  vs person the camera's person event in HA -> name (negative: before it)
  calls     ML requests, and the ML CPU seconds they cost
  missed    names the reference run found that the policy never published
  extra     names the policy published that the reference run did not

    python tools/replay.py sim <clips dir> <gallery.npz> [policy ...]
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import statistics

from gal import Gal
import numpy as np
from replay import _load, unemb

(decision, gallery_mod) = _load("decision", "gallery")
Rules, Session, Match = decision.Rules, decision.Session, gallery_mod.Match

MIN_FACE_PX, MIN_FACE_SCORE = 48, 0.7
CATCHUP_S = 0.08  # hot stream: decoder catch-up to the newest frame (measured 55-118 ms)
PREROLL_S = 0.013  # buffered keyframe decode
CONTENTION = float(os.environ.get("CONTENTION", 1.48))  # two requests in flight (CPU; GPU measured 1.79)
ML_SCALE = float(os.environ.get("ML_SCALE", 1.0))  # other hardware: e.g. 0.58 for OpenVINO on a UHD 630
DT = 0.01

OLD_RULES = Rules(0.5, 0.06, 2)
NEW_RULES = Rules(0.58, 0.12, 2, track_mean=True, track_window=8, unknown_distance=0.68)


@dataclass
class Policy:
    name: str
    rules: Rules = field(default_factory=lambda: NEW_RULES)
    old: bool = False  # the 0.1 engine: edge-started visits, fixed timeout, settled stop
    arm_on_motion: bool = True  # stage 1: detect at arm_interval while motion is on
    arm_interval: float = 0.5
    fast_interval: float = 0.1  # stage 2 with an unnamed face (the integration's default 10 fps)
    slow_interval: float = 1.0  # stage 2 when every face in view has a name
    concurrency: int = 2
    grace: float = 3.0  # stage 2 continues this long after the last trigger / face
    preroll: bool = True  # on a cold start, also send the buffered keyframe first
    overlap: bool = False  # the next frame is encoded while the current one is at the backend


POLICIES = {
    "old": Policy("old", OLD_RULES, old=True, arm_on_motion=False, fast_interval=0.2, slow_interval=0.2),
    "old+rules": Policy("old+rules", NEW_RULES, old=True, arm_on_motion=False, fast_interval=0.2, slow_interval=0.2),
    "new": Policy("new"),
    "new-noarm": Policy("new-noarm", arm_on_motion=False),
    "new-c1": Policy("new-c1", concurrency=1),
    "new-5fps": Policy("new-5fps", fast_interval=0.2),
    "new-nopreroll": Policy("new-nopreroll", preroll=False),
    "new-3fps": Policy("new-3fps", fast_interval=0.33),
    "new-5fps-c1": Policy("new-5fps-c1", fast_interval=0.2, concurrency=1),
    "new-5fps-arm1": Policy("new-5fps-arm1", fast_interval=0.2, arm_interval=1.0),
    "new-c1-overlap": Policy("new-c1-overlap", concurrency=1, overlap=True),
    "new-5fps-c1-arm1": Policy("new-5fps-c1-arm1", fast_interval=0.2, arm_interval=1.0, concurrency=1),
}


class Matcher:
    """Gallery lookups, cached per face (the same frames recur across policies)."""

    def __init__(self, g: Gal) -> None:
        self.g = g

    def __call__(self, v: np.ndarray) -> Match:
        pid, name, dist, margin = self.g.match(v)
        return Match(pid, name, dist, margin)

    def face(self, f: dict) -> tuple[Match, np.ndarray]:
        # kept on the face record itself: object ids are reused across clips
        if "_m" not in f:
            v = unemb(f["e"])
            f["_m"] = (self(v), v)
        return f["_m"]


def _usable(f: dict) -> bool:
    b = f["box"]
    return f["score"] >= MIN_FACE_SCORE and min(b[2] - b[0], b[3] - b[1]) >= MIN_FACE_PX


def _faces(row: dict, mt: Matcher) -> list:
    out = []
    for f in row["faces"]:
        if _usable(f):
            m, v = mt.face(f)
            out.append((tuple(f["box"]), m, v))
    return out


def _edges(ev: list, state: str) -> list[float]:
    return [t for t, s in ev if s == state]


def _on_at(ev: list, t: float) -> bool:
    cur = False
    for et, s in ev:
        if et > t:
            break
        cur = s == "on"
    return cur


def reference(frames: list, rules: Rules, mt: Matcher) -> dict[str, float]:
    """Every scanned frame (10 fps), no gating and no ML delay: for each name,
    the earliest time it could be decided. A pipeline can only add to this."""
    s = Session(rules, matcher=mt)
    out = {}
    for r in frames:
        for m in s.add_frame(_faces(r, mt), r["w"], r["h"], at=r["t"]):
            out.setdefault(m.name, r["t"])
    return out


def simulate(p: Policy, frames: list, motion: list, person: list, end: float, mt: Matcher) -> dict:
    grid = [r["t"] for r in frames]

    def frame_at(t: float):
        i = max(0, min(len(grid) - 1, int(t * 10 + 1e-6)))
        while i > 0 and grid[i] > t:
            i -= 1
        return frames[i]

    inflight: list[tuple[float, dict, int]] = []  # done, row, visit id
    published: dict[str, float] = {}
    calls, cpu = 0, 0.0
    session: Session | None = None
    visit_id = 0
    stage2_until = -1.0
    visit_end = hard_end = -1.0
    last_sent_t = -1.0
    next_send = 0.0
    prev_person = _on_at(person, -0.001)
    calls_in_visit = [0]
    t = 0.0

    def send(now: float, row: dict, extra: float) -> None:
        nonlocal calls, cpu, last_sent_t
        base = row["ml_ms"] / 1000 * ML_SCALE
        cost = base * (CONTENTION if inflight else 1.0)
        # with overlap the next frame is encoded while this one is at the backend:
        # only a frame sent from idle (nothing in flight before) pays its encode
        enc = 0.0 if (p.overlap and calls_in_visit[0]) else row["enc_ms"] / 1000
        calls_in_visit[0] += 1
        inflight.append((now + extra + enc + cost, row, visit_id))
        calls += 1
        cpu += base
        last_sent_t = row["t"]

    while t <= end:
        person_now = _on_at(person, t)
        rising = person_now and not prev_person
        prev_person = person_now
        # ---- completions
        for item in [x for x in inflight if x[0] <= t]:
            inflight.remove(item)
            _, row, vid = item
            if session is None or vid != visit_id:
                continue
            found = _faces(row, mt)
            if found and not p.old:
                stage2_until = max(stage2_until, t + p.grace)
            for m in session.add_frame(found, row["w"], row["h"], at=row["t"]):
                published.setdefault(m.name, t)
        # ---- stage control
        if p.old:
            if rising:
                if t < visit_end:
                    visit_end = min(max(visit_end, t + 10.0), hard_end)
                else:
                    visit_id += 1
                    session = Session(p.rules, matcher=mt)
                    visit_end, hard_end = t + 10.0, t + 30.0
                    send(t, frame_at(t - (t % 1.0)), PREROLL_S)
                    send(t, frame_at(t), CATCHUP_S)
                    next_send = t + p.fast_interval
            if session is not None and t < visit_end and session.settled():
                visit_end = t
            if session is not None and t >= visit_end:
                session = None
            active = t < visit_end
            interval = p.fast_interval
        else:
            if person_now:
                stage2_until = max(stage2_until, t + p.grace)
            armed = p.arm_on_motion and _on_at(motion, t)
            stage2 = t < stage2_until
            active = stage2 or armed
            if active and session is None:
                visit_id += 1
                session = Session(p.rules, matcher=mt)
                next_send = t + CATCHUP_S
                if p.preroll:
                    send(t, frame_at(t - (t % 1.0)), PREROLL_S)
            if not active and session is not None and not inflight:
                session = None
            if stage2 and session is not None:
                fast = session.undecided_in_view(t, 1.0) or not session.present(t, 1.0)
                interval = p.fast_interval if fast else p.slow_interval
            else:
                interval = p.arm_interval
        # ---- send
        if active and session is not None and t >= next_send and len(inflight) < p.concurrency:
            row = frame_at(t)
            if row["t"] != last_sent_t:
                send(t, row, 0.0)
                next_send = t + interval
        t = round(t + DT, 4)
    return {"published": published, "calls": calls, "cpu": cpu}


def run(clips: str, gallery: str, *names: str) -> None:
    meta = {c["file"]: c for c in json.load(open(os.path.join(clips, "events.json")))}
    mt = Matcher(Gal.load(gallery))
    policies = [POLICIES[n] for n in (names or POLICIES)]
    agg = {p.name: {"lat": [], "vsp": [], "calls": 0, "cpu": 0.0, "missed": 0, "extra": []} for p in policies}
    total = 0
    for fn in sorted(os.listdir(os.path.join(clips, "scan"))):
        data = json.load(open(os.path.join(clips, "scan", fn)))
        c = meta[data["file"]]
        frames = data["frames"]
        if not frames:
            continue
        ref = reference(frames, NEW_RULES, mt)
        total += len(ref)
        p_on = [x for x in _edges(c["person"], "on") if x >= 0]
        lines = [
            f"{data['file'][:15]} ref={ {k: round(v, 1) for k, v in ref.items()} } person@{[round(x, 1) for x in p_on]}"
        ]
        for p in policies:
            r = simulate(p, frames, c["motion"], c["person"], frames[-1]["t"], mt)
            a = agg[p.name]
            a["calls"] += r["calls"]
            a["cpu"] += r["cpu"]
            for name, tv in ref.items():
                if name in r["published"]:
                    tp = r["published"][name]
                    a["lat"].append(tp - tv)
                    if p_on:
                        a["vsp"].append(tp - min(p_on, key=lambda x: abs(tp - x)))
                else:
                    a["missed"] += 1
            a["extra"] += [f"{data['file'][:15]}:{n}" for n in set(r["published"]) - set(ref)]
            if ref or r["published"]:
                lines.append(f"  {p.name:<14}{[(k, round(v, 2)) for k, v in r['published'].items()]}")
        print("\n".join(lines))
    print(f"\nnames in the reference run (every frame, new rules): {total}")
    print(
        f"{'policy':<14}{'p50':>6}{'p90':>6}{'max':>6}  {'vs person':>9}  {'missed':>6} {'extra':>5} {'calls':>6} {'ML s':>6}"
    )
    for p in policies:
        a = agg[p.name]
        lat = sorted(a["lat"])
        q = (lambda f: lat[min(len(lat) - 1, int(len(lat) * f))]) if lat else (lambda f: float("nan"))
        vsp = statistics.median(a["vsp"]) if a["vsp"] else float("nan")
        print(
            f"{p.name:<14}{q(0.5):6.2f}{q(0.9):6.2f}{(lat[-1] if lat else float('nan')):6.2f}  {vsp:9.2f}  "
            f"{a['missed']:>6} {len(a['extra']):>5} {a['calls']:>6} {a['cpu']:6.0f}"
        )
        if a["extra"]:
            print(f"{'':<14}extra: {a['extra']}")
