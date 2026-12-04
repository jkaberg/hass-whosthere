"""Contact sheets of the face tracks in the scanned clips, for ground-truth labels.

Each track (one face followed across frames) gets a code such as 1203-121307-T2 and a
row of crops. Labels go into <clips>/labels.json as {"1203-121307-T2": "Joel"} with
"stranger" for people not in Immich and "skip" for unusable tracks.

    python tools/label.py <clips dir> [scan subdir]
"""

from __future__ import annotations

import json
import os
import sys

import av
from PIL import Image, ImageDraw
from replay import _load

MIN_PX, MIN_SCORE = 32, 0.6  # looser than the integration: label what a person can judge
CELL = 128


def tracks(frames: list) -> list[list[tuple[float, list, int, int]]]:
    """Group faces into tracks: (t, box, w, h, face) per sighting. Same association as the integration."""
    (decision,) = _load("decision")
    out: list[dict] = []
    for r in frames:
        used = set()
        for f in r["faces"]:
            b = f["box"]
            if f["score"] < MIN_SCORE or min(b[2] - b[0], b[3] - b[1]) < MIN_PX:
                continue
            nb = (b[0] / r["w"], b[1] / r["h"], b[2] / r["w"], b[3] / r["h"])
            best = None
            for i, tr in enumerate(out):
                if i in used or r["t"] - tr["t"] > 2.0 or not decision._near(tr["box"], nb):
                    continue
                best = i
                break
            if best is None:
                out.append({"box": nb, "t": r["t"], "items": []})
                best = len(out) - 1
            used.add(best)
            out[best].update(box=nb, t=r["t"])
            out[best]["items"].append((r["t"], b, r["w"], r["h"], f))
    return [t["items"] for t in out if len(t["items"]) >= 3]


def _grab(path: str, times: list[float]) -> dict:
    c = av.open(path)
    v = c.streams.video[0]
    want, got = sorted(set(times)), {}
    for f in c.decode(v):
        t = float(f.pts * f.time_base)
        while want and t >= want[0] - 0.02:
            got[want.pop(0)] = f.to_image()
        if not want:
            break
    c.close()
    return got


def main(clips: str, sub: str = "scan") -> None:
    files = sorted(os.listdir(os.path.join(clips, sub)))
    rows: list[tuple[str, list[Image.Image], str]] = []
    index = {}
    for fn in files:
        data = json.load(open(os.path.join(clips, sub, fn)))
        trs = tracks(data["frames"])
        if not trs:
            continue
        picks = []
        for tr in trs:
            # the 5 largest sightings, in time order
            big = sorted(sorted(tr, key=lambda x: -(x[1][2] - x[1][0]))[:5], key=lambda x: x[0])
            picks.append(big)
        imgs = _grab(os.path.join(clips, data["file"]), [p[0] for big in picks for p in big])
        for k, big in enumerate(picks, 1):
            code = f"{data['file'][4:8]}-{data['file'][9:15]}-T{k}"  # stable across rescans
            index[code] = {
                "file": data["file"],
                "t": [*[tr[0] for tr in trs[k - 1]][:1], trs[k - 1][-1][0]],
                "sightings": len(trs[k - 1]),
            }
            cells = []
            for t, b, w, h, *_ in big:
                im = imgs[t]
                sx, sy = im.width / w, im.height / h
                bw, bh = (b[2] - b[0]) * sx, (b[3] - b[1]) * sy
                box = (b[0] * sx - bw * 0.5, b[1] * sy - bh * 0.5, b[2] * sx + bw * 0.5, b[3] * sy + bh * 0.5)
                cells.append(im.crop(tuple(int(x) for x in box)).resize((CELL, CELL)))
            rows.append(
                (
                    code,
                    cells,
                    f"{data['file'][:15]} {trs[k - 1][0][0]:.0f}-{trs[k - 1][-1][0]:.0f}s n={len(trs[k - 1])}",
                )
            )
    out_dir = os.path.join(clips, "sheets")
    os.makedirs(out_dir, exist_ok=True)
    per = 12
    for i in range(0, len(rows), per):
        chunk = rows[i : i + per]
        sheet = Image.new("RGB", (220 + 5 * CELL, len(chunk) * (CELL + 6)), "white")
        d = ImageDraw.Draw(sheet)
        for j, (code, cells, info) in enumerate(chunk):
            y = j * (CELL + 6)
            d.text((6, y + 40), code, fill="black")
            d.text((6, y + 60), info[:30], fill="gray")
            for k, c in enumerate(cells):
                sheet.paste(c, (220 + k * CELL, y))
        path = os.path.join(out_dir, f"sheet{i // per + 1}.jpg")
        sheet.save(path, quality=85)
        print(path)
    json.dump(index, open(os.path.join(clips, "tracks.json"), "w"), indent=1)
    print(f"{len(rows)} tracks")


if __name__ == "__main__":
    main(*sys.argv[1:])
