"""End-to-end replay benchmark on the camera's own person recordings.

Two steps, so pipeline policies can be compared without re-running ML:

    scan  Decode every clip at SCAN_FPS, encode each frame like the stream
          reader does, send it to Immich ML (one request at a time, so the
          measured time is the real per-frame cost) and match the faces
          against the saved gallery. Results are cached per clip as JSON.
    sim   Replay the cached frames through a pipeline policy (old and new)
          with the measured ML and stream timings, against the motion and
          person events Home Assistant recorded for each clip.

Clips and events come from tools/fetch_clips.py and the recorder history.
Needs av, numpy, pillow and aiohttp; no Home Assistant.

    python tools/replay.py scan  <clips dir> <ml url> [nocrops]
    python tools/replay.py sim   <clips dir> [policy ...]
"""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import os
import sys
import time
import types

import aiohttp
import av
import numpy as np

SCAN_FPS = 10.0

_COMPONENT = os.path.join(os.path.dirname(__file__), "..", "custom_components", "whosthere")


def _load(*names: str) -> list[types.ModuleType]:
    """Import integration modules without running its __init__ (no Home Assistant)."""
    if "wt" not in sys.modules:
        pkg = types.ModuleType("wt")
        pkg.__path__ = [os.path.abspath(_COMPONENT)]
        sys.modules["wt"] = pkg
    return [importlib.import_module(f"wt.{n}") for n in names]


# ================================================================== scan


def _is_gray(frame) -> bool:
    """Infrared night image: no colour."""
    a = frame.reformat(width=160, height=120, format="rgb24").to_ndarray().astype("int16")
    return float(abs(a[..., 0] - a[..., 1]).mean() + abs(a[..., 1] - a[..., 2]).mean()) < 4.0


def _emb(e) -> str:
    """Embedding as base64 float16 (compact JSON)."""
    return base64.b64encode(np.asarray(e, np.float16).tobytes()).decode()


def unemb(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32)


def _frames(path: str, fps: float):
    """(seconds into the clip, av frame, JPEG, width, height, encode ms) at about `fps`."""
    (stream,) = _load("stream")
    c = av.open(path)
    v = c.streams.video[0]
    v.codec_context.thread_type = "AUTO"
    nxt = 0.0
    try:
        for f in c.decode(v):
            t = float(f.pts * f.time_base)
            if t + 1e-3 < nxt:
                continue
            nxt = t + 1.0 / fps
            t0 = time.perf_counter()
            jpeg, w, h = stream._encode(f, 1920)
            enc = (time.perf_counter() - t0) * 1000
            yield t, f, jpeg, w, h, enc
    finally:
        c.close()


def _crops(frame, boxes: list, w: int, h: int) -> list[bytes | None]:
    """Each face cut from the full-resolution frame, padded like the old gallery crops (blocking)."""
    stream, imaging = _load("stream", "imaging")
    full, fw, fh = stream._encode(frame, 1 << 14)
    sx = fw / w
    return [imaging.crop_face(full, tuple(x * sx for x in b), fw, fh, 0.6, 512) for b in boxes]


async def scan(clips: str, ml_url: str, crops: str = "crops") -> None:
    """Every face with its embedding, and for usable faces a second embedding
    from a full-resolution crop ("nocrops" skips those: twice as fast).
    No gallery: matching happens in sim and accuracy."""
    (immich,) = _load("immich")
    meta = json.load(open(os.path.join(clips, "events.json")))
    out_dir = os.path.join(clips, "scan")
    os.makedirs(out_dir, exist_ok=True)
    loop = asyncio.get_running_loop()
    async with aiohttp.ClientSession() as s:
        ml = immich.ImmichML(s, ml_url)
        # load the models first, so the first frame's time is not a model load
        first = next(_frames(os.path.join(clips, meta[0]["file"]), 1.0))
        await ml.detect(first[2], timeout=60)
        for n, clip in enumerate(meta, 1):
            out = os.path.join(out_dir, clip["file"] + ".json")
            if os.path.exists(out):
                continue
            rows = []
            gen = _frames(os.path.join(clips, clip["file"]), SCAN_FPS)
            while (item := await loop.run_in_executor(None, next, gen, None)) is not None:
                t, frame, jpeg, w, h, enc_ms = item
                t0 = time.perf_counter()
                faces, iw, ih = await ml.detect(jpeg, timeout=30)
                ml_ms = (time.perf_counter() - t0) * 1000
                iw, ih = iw or w, ih or h
                gray = await loop.run_in_executor(None, _is_gray, frame)
                recs = [
                    {"box": [round(x, 1) for x in f.box], "score": round(f.score, 3), "e": _emb(f.embedding)}
                    for f in faces
                ]
                big = [
                    i
                    for i, f in enumerate(faces)
                    if f.score >= 0.5 and min(f.box[2] - f.box[0], f.box[3] - f.box[1]) >= 24
                ]
                if big and crops != "nocrops":
                    crops = await loop.run_in_executor(None, _crops, frame, [faces[i].box for i in big], iw, ih)
                    for i, c in zip(big, crops, strict=True):
                        if not c:
                            continue
                        found = await ml.faces(c, timeout=30)
                        if found:
                            best = max(found, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
                            recs[i]["ce"] = _emb(best.embedding)
                rows.append(
                    {
                        "t": round(t, 3),
                        "w": iw,
                        "h": ih,
                        "enc_ms": round(enc_ms, 1),
                        "ml_ms": round(ml_ms, 1),
                        "gray": gray,
                        "faces": recs,
                    }
                )
            with open(out + ".tmp", "w") as fh:
                json.dump({"file": clip["file"], "frames": rows}, fh)
            os.replace(out + ".tmp", out)
            seen = sum(1 for r in rows if r["faces"])
            print(f"{n}/{len(meta)} {clip['file']}: {len(rows)} frames, {seen} with faces", flush=True)


# ================================================================== contention


async def contention(clips: str, ml_url: str, n: int = 40) -> None:
    """ML time per frame with 1 and with 2 requests in flight (same frames)."""
    (immich,) = _load("immich")
    meta = json.load(open(os.path.join(clips, "events.json")))
    jpegs = [f[2] for f in _frames(os.path.join(clips, meta[0]["file"]), 2.0)][:n]
    async with aiohttp.ClientSession() as s:
        ml = immich.ImmichML(s, ml_url)
        await ml.detect(jpegs[0], 60)

        async def timed(j):
            t0 = time.perf_counter()
            await ml.detect(j, 30)
            return (time.perf_counter() - t0) * 1000

        one = [await timed(j) for j in jpegs]
        t0 = time.perf_counter()
        two = []
        for i in range(0, len(jpegs) - 1, 2):
            two += await asyncio.gather(timed(jpegs[i]), timed(jpegs[i + 1]))
        wall2 = (time.perf_counter() - t0) / len(jpegs) * 1000
    med = lambda a: sorted(a)[len(a) // 2]  # noqa: E731
    print(f"1 in flight: {med(one):.0f} ms per request")
    print(
        f"2 in flight: {med(two):.0f} ms per request, {wall2:.0f} ms wall per frame"
        f" (contention x{med(two) / med(one):.2f})"
    )


# ================================================================== main


def main() -> None:
    cmd, *args = sys.argv[1:]
    if cmd == "scan":
        asyncio.run(scan(*args))
    elif cmd == "contention":
        asyncio.run(contention(*args))
    elif cmd == "sim":
        from sim import run

        run(*args)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
