"""Decision rules against labelled doorbell tracks.

Ground truth: <clips>/labels.json, {"1203-121307-T2": "Joel" | "stranger" | "skip"}
(codes from label.py). Every labelled track is replayed sighting by sighting
under each configuration; a rule decides the first time it fires.

    gallery   old crops (v1 sync) or Immich's own DB embeddings (+ enrolled)
    source    the face's embedding from the 1920 px frame, or the full-res crop
    mode      frame: per-frame votes (the 0.1 rule, min_frames agreeing frames)
              mean: running mean of the track's normalised embeddings
    rule      max distance, min margin, min sightings

Reports, per configuration, the best rules with zero wrong names: wrong means a
name other than the label, including any name for a stranger.

    python tools/accuracy.py <clips dir> <gallery.npz> [<gallery2.npz> ...]
"""

from __future__ import annotations

from collections import Counter
import itertools
import json
import os
import sys

from gal import Gal, _norm
from label import tracks
import numpy as np
from replay import unemb

MIN_PX, MIN_SCORE = 48, 0.7
DISTS = [round(x, 2) for x in np.arange(0.40, 0.76, 0.02)]
MARGINS = [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.21, 0.25]
MIN_N = [1, 2, 3, 4]


def labelled(clips: str) -> list[tuple[str, str, list]]:
    labels = json.load(open(os.path.join(clips, "labels.json")))
    out = []
    for fn in sorted(os.listdir(os.path.join(clips, "scan"))):
        data = json.load(open(os.path.join(clips, "scan", fn)))
        for k, tr in enumerate(tracks(data["frames"]), 1):
            code = f"{data['file'][4:8]}-{data['file'][9:15]}-T{k}"
            lab = labels.get(code)
            if lab and lab != "skip":
                use = [
                    s for s in tr if s[4]["score"] >= MIN_SCORE and min(s[1][2] - s[1][0], s[1][3] - s[1][1]) >= MIN_PX
                ]
                if use:
                    out.append((code, lab, use))
    return out


def _vec(s, source: str):
    f = s[4]
    if source == "crop":
        return unemb(f["ce"]) if "ce" in f else None
    return unemb(f["e"])


def run_track(g: Gal, sightings: list, source: str, mode: str, d: float, m: float, n: int):
    """(name, index of the deciding sighting) or (None, None)."""
    votes: Counter = Counter()
    acc = np.zeros(512, np.float32)
    k = 0
    for i, s in enumerate(sightings):
        v = _vec(s, source)
        if v is None:
            continue
        k += 1
        if mode == "mean":
            acc += _norm(v)
            b = g.best(acc / k)
        else:
            b = g.best(v)
        o = np.argsort(b)
        dist, margin = float(b[o[0]]), float(b[o[1]] - b[o[0]])
        name = g.names[o[0]]
        ok = dist <= d and margin >= m
        if mode == "mean":
            if ok and k >= n:
                return name, i
        else:
            if ok:
                votes[name] += 1
                others = max((c for x, c in votes.items() if x != name), default=0)
                if votes[name] - others >= n:
                    return name, i
    return None, None


def evaluate(g: Gal, data: list, source: str, mode: str):
    rows = []
    for d, m, n in itertools.product(DISTS, MARGINS, MIN_N):
        right = wrong = 0
        lat = []
        for _code, lab, sightings in data:
            name, i = run_track(g, sightings, source, mode, d, m, n)
            if name is None:
                continue
            if lab != "stranger" and name.casefold() == lab.casefold():
                right += 1
                lat.append(sightings[i][0] - sightings[0][0])
            else:
                wrong += 1
        rows.append((wrong, -right, d, m, n, right, float(np.median(lat)) if lat else None))
    return rows


def enrolled(g_path: str, data: list, hold_out_clip: str, source: str) -> Gal:
    """Gallery plus the labelled doorbell faces of every OTHER clip (simulated enrollment)."""
    base = Gal.load(g_path)
    with np.load(g_path, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta"]).decode())
        people = [
            (p["id"], p["name"], list(p.get("faces", [])), z[f"e{i}"].astype(np.float32).reshape(-1, 512))
            for i, p in enumerate(meta["people"])
        ]
    extra: dict[str, list] = {}
    for code, lab, sightings in data:
        if lab == "stranger" or code.rsplit("-", 1)[0] == hold_out_clip:
            continue
        for s in sightings[::3]:
            v = _vec(s, source)
            if v is not None:
                extra.setdefault(lab.casefold(), []).append(_norm(v))
    people = [
        (
            pid,
            name,
            fids + [f"cam{i}" for i in range(len(extra.get(name.casefold(), [])))],
            np.concatenate([emb, np.array(extra.get(name.casefold(), []), np.float32).reshape(-1, 512)]),
        )
        for pid, name, fids, emb in people
    ]
    del base
    return Gal(people)


def main(clips: str, *galleries: str) -> None:
    data = labelled(clips)
    names = Counter(lab for _, lab, _ in data)
    print(f"{len(data)} labelled tracks: {dict(names)}\n")
    print(
        f"{'gallery':<16}{'source':<7}{'mode':<6} best zero-wrong rules (dist, margin, n -> right, median s to decide)"
    )
    for gp in galleries:
        g = Gal.load(gp)
        for source, mode in itertools.product(("frame", "crop"), ("frame", "mean")):
            rows = sorted(evaluate(g, data, source, mode))
            safe = [r for r in rows if r[0] == 0]
            best = sorted(safe, key=lambda r: (-r[5], r[6] or 99))[:3]
            txt = "  ".join(f"({r[2]}, {r[3]}, {r[4]} -> {r[5]}, {r[6] and round(r[6], 1)}s)" for r in best)
            print(f"{os.path.basename(gp)[:15]:<16}{source:<7}{mode:<6} {txt}")
            if mode == "mean":
                # leave-one-clip-out enrollment of labelled doorbell faces
                tot_right = tot_wrong = 0
                d, m, n = best[0][2:5] if best else (0.55, 0.12, 2)
                for code, lab, sightings in data:
                    clip = code.rsplit("-", 1)[0]
                    ge = enrolled(gp, data, clip, source)
                    name, _ = run_track(ge, sightings, source, mode, d, m, n)
                    if name is None:
                        continue
                    if lab != "stranger" and name.casefold() == lab.casefold():
                        tot_right += 1
                    else:
                        tot_wrong += 1
                print(
                    f"{'':<16}{'':<7}{'':<6} + enrolled doorbell faces, same rule: right {tot_right}, wrong {tot_wrong}"
                )
    # how far apart are the classes (track mean, crops, per gallery)
    for gp in galleries:
        g = Gal.load(gp)
        print(f"\n{os.path.basename(gp)}: track-mean distance to the true name / best other, and margin")
        for code, lab, sightings in data:
            vs = [v for v in (_vec(s, "crop") for s in sightings) if v is not None] or [
                _vec(s, "frame") for s in sightings
            ]
            b = g.best(np.mean([_norm(v) for v in vs], axis=0))
            o = np.argsort(b)
            true = next((i for i, x in enumerate(g.names) if x.casefold() == lab.casefold()), None)
            td = f"{b[true]:.3f}" if true is not None else "  -  "
            print(
                f"  {code:<18}{lab:<10} true {td}  top {g.names[o[0]]:<10}{b[o[0]]:.3f}  margin {b[o[1]] - b[o[0]]:.3f}  n={len(vs)}"
            )


def calibrate(clips: str, *galleries: str) -> None:
    """Label-free: each face belongs to at most one named person, so its
    distance to every OTHER name is a known non-match. The closest of those
    sets how low a cutoff must be; genuine matches show up as tracks whose
    best name is far ahead of that."""
    data = []
    for fn in sorted(os.listdir(os.path.join(clips, "scan"))):
        d = json.load(open(os.path.join(clips, "scan", fn)))
        for k, tr in enumerate(tracks(d["frames"]), 1):
            use = [s for s in tr if s[4]["score"] >= MIN_SCORE and min(s[1][2] - s[1][0], s[1][3] - s[1][1]) >= MIN_PX]
            if len(use) >= 2:
                data.append(
                    (f"{d['file'][4:8]}-{d['file'][9:15]}-T{k}", use, any(r.get("gray") for r in d["frames"][:3]))
                )
    print(f"{len(data)} face tracks with >= 2 usable sightings\n")
    for gp in galleries:
        g = Gal.load(gp)
        for source in ("frame", "crop"):
            print(f"== {os.path.basename(gp)}  source={source}")
            imp_frame, imp_mean = [], []
            rows = []
            for code, sightings, night in data:
                vs = [v for v in (_vec(s, source) for s in sightings) if v is not None]
                if len(vs) < 2:
                    continue
                for v in vs:
                    b = np.sort(g.best(v))
                    imp_frame.append(b[1])  # nearest other name: never the right one
                b = g.best(np.mean([_norm(v) for v in vs], axis=0))
                o = np.argsort(b)
                imp_mean.append(b[o[1]])
                rows.append((code, g.names[o[0]], b[o[0]], b[o[1]] - b[o[0]], len(vs), night))
            q = lambda a, p: float(np.percentile(a, p))  # noqa: E731
            print(
                f"  nearest wrong name, per frame:  min {min(imp_frame):.3f}  p1 {q(imp_frame, 1):.3f}  p5 {q(imp_frame, 5):.3f}  (n={len(imp_frame)})"
            )
            print(
                f"  nearest wrong name, track mean: min {min(imp_mean):.3f}  p5 {q(imp_mean, 5):.3f}  (n={len(imp_mean)})"
            )
            for code, name, d1, margin, n, night in sorted(rows, key=lambda r: r[2]):
                print(f"    {code:<16} {'IR ' if night else '   '}best {name:<14}{d1:.3f}  margin {margin:.3f}  n={n}")
            print()


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "calibrate":
    calibrate(*sys.argv[2:])
    sys.exit()


def _agg(kind: str, vs: list, qs: list) -> np.ndarray:
    """Combine a track's first k embeddings (unit vectors) with qualities."""
    V, Q = np.array(vs), np.array(qs)
    if kind == "mean":
        return V.mean(0)
    if kind == "weighted":
        return (V * Q[:, None]).sum(0) / Q.sum()
    if kind == "last8":
        return V[-8:].mean(0)
    if kind == "best5":
        return V[np.argsort(-Q)[:5]].mean(0)
    raise ValueError(kind)


def aggregation(clips: str, gallery: str, max_d: float = 0.60, min_m: float = 0.12) -> None:
    """Ways of combining a track's frames, on every prefix (decisions happen on
    prefixes): how soon the true name passes, and how close a wrong name gets.
    The true name of a track is what the full track averages to when that is
    clear (<= 0.58, margin >= 0.15); other tracks are treated as strangers."""
    g = Gal.load(gallery)
    kinds = ("mean", "weighted", "last8", "best5")
    res = {k: {"t": [], "imp": [], "stranger": [], "wrong": 0} for k in kinds}
    n_gen = n_str = 0
    for fn in sorted(os.listdir(os.path.join(clips, "scan"))):
        d = json.load(open(os.path.join(clips, "scan", fn)))
        for tr in tracks(d["frames"]):
            use = [s for s in tr if s[4]["score"] >= MIN_SCORE and min(s[1][2] - s[1][0], s[1][3] - s[1][1]) >= MIN_PX]
            if len(use) < 2:
                continue
            vs = [_norm(unemb(s[4]["e"])) for s in use]
            qs = [s[4]["score"] * min(s[1][2] - s[1][0], s[1][3] - s[1][1]) for s in use]
            full = g.best(np.mean(vs, 0))
            o = np.argsort(full)
            true = int(o[0]) if full[o[0]] <= 0.58 and full[o[1]] - full[o[0]] >= 0.15 else None
            n_gen += true is not None
            n_str += true is None
            for k in kinds:
                r = res[k]
                hit = None
                for i in range(2, len(use) + 1):
                    b = g.best(_agg(k, vs[:i], qs[:i]))
                    oo = np.argsort(b)
                    passes = b[oo[0]] <= max_d and b[oo[1]] - b[oo[0]] >= min_m
                    others = np.delete(b, true) if true is not None else b
                    (r["imp"] if true is not None else r["stranger"]).append(float(others.min()))
                    if passes and hit is None:
                        hit = use[i - 1][0] - use[0][0]
                        # wrong: a name other than what the whole track averages to
                        if int(oo[0]) != int(o[0]):
                            r["wrong"] += 1
                        if true is None:
                            r.setdefault("unclear", []).append(
                                f"{fn[:15]} {g.names[oo[0]]} {b[oo[0]]:.3f}/{b[oo[1]] - b[oo[0]]:.3f}"
                            )
                if true is not None:
                    r["t"].append(hit)
    print(f"{n_gen} clearly named tracks, {n_str} others (strangers or unclear); rule {max_d}/{min_m}\n")
    print(
        f"{'combine':<10}{'named':>6}{'median s':>9}{'max s':>7}{'wrong':>6}  {'nearest look-alike':>18}  {'closest name, others':>20}"
    )
    for k in kinds:
        r = res[k]
        if r.get("unclear"):
            print(f"  {k}: named on tracks that were not clear as a whole: {r['unclear']}")
    for k in kinds:
        r = res[k]
        t = [x for x in r["t"] if x is not None]
        print(
            f"{k:<10}{len(t):>3}/{len(r['t']):<2}{(np.median(t) if t else float('nan')):9.2f}{(max(t) if t else float('nan')):7.2f}"
            f"{r['wrong']:>6}  {min(r['imp']):18.3f}  {min(r['stranger']) if r['stranger'] else float('nan'):20.3f}"
        )


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "aggregation":
    aggregation(*sys.argv[2:4], *(float(x) for x in sys.argv[4:]))
    sys.exit()


if __name__ == "__main__":
    main(*sys.argv[1:])
