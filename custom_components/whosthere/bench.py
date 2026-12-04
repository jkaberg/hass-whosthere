"""whosthere.benchmark: time every step of the pipeline against the real camera.

Cold: open the stream with a set of FFmpeg options and time connect, first
packet, first keyframe and first decoded frame. Hot: keep the stream open and
time what a visit costs from the buffer. Also encode sizes, Immich ML and the
camera snapshot. Results never contain the stream URL.
"""

from __future__ import annotations

import io
import json
import random
import time
from typing import Any
from urllib.parse import quote, urlsplit

import av
from homeassistant.components.camera import async_get_image, async_get_stream_source
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse

from .const import DOMAIN

BASE = {"rtsp_transport": "tcp", "fflags": "nobuffer", "flags": "low_delay"}
VARIANTS: dict[str, dict[str, str]] = {
    "current": BASE,
    "small_probe": {**BASE, "probesize": "32768", "analyzeduration": "0"},
    "tiny_probe": {**BASE, "probesize": "4096", "analyzeduration": "0", "fpsprobesize": "0"},
}


def _engine(entry):
    """The first camera of a Who's There entry (cameras are subentries)."""
    return next(iter(entry.runtime_data.engines.values()))


def _ms(a: float, b: float | None) -> float | None:
    return None if b is None else round((b - a) * 1000, 1)


def _safe(url: str, fn, *args):
    """Run one measurement; an error becomes its result, without the stream URL."""
    try:
        return fn(*args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}".replace(url, "<url>")[:300]}


def _cold(url: str, options: dict, gop_wait: float = 12.0) -> dict:
    t0 = time.monotonic()
    out: dict[str, Any] = {}
    c = av.open(url, options=options, timeout=(10, 10))
    t_open = time.monotonic()
    try:
        s = c.streams.video[0]
        ctx = s.codec_context
        ctx.thread_type = "AUTO"
        out.update(codec=ctx.name, width=ctx.width, height=ctx.height, fps=float(s.average_rate or 0) or None)
        t_pkt = t_key = t_dec = None
        keys: list[float] = []
        pkts_in_gop = 0
        skipped_before_key = 0
        for pkt in c.demux(s):
            if not pkt.size:
                continue
            now = time.monotonic()
            t_pkt = t_pkt or now
            if pkt.is_keyframe:
                keys.append(now)
                if len(keys) == 1:
                    t_key = now
                    td = time.monotonic()
                    frames = ctx.decode(pkt)
                    if frames:
                        t_dec = time.monotonic()
                        out["keyframe_decode_ms"] = _ms(td, t_dec)
                        out["keyframe_bytes"] = pkt.size
                if len(keys) == 2:
                    break
            elif keys:
                pkts_in_gop += 1
            else:
                skipped_before_key += 1
            if now - t0 > gop_wait:
                break
        out.update(
            open_ms=_ms(t0, t_open),
            first_packet_ms=_ms(t0, t_pkt),
            first_keyframe_ms=_ms(t0, t_key),
            first_frame_ms=_ms(t0, t_dec),
            packets_before_keyframe=skipped_before_key,
            gop_s=round(keys[1] - keys[0], 2) if len(keys) == 2 else None,
            gop_packets=pkts_in_gop + 1 if len(keys) == 2 else None,
        )
    finally:
        c.close()
    return out


def _encode_variants(frame: av.VideoFrame) -> tuple[dict, dict[int, bytes]]:
    res: dict[str, Any] = {}
    jpegs: dict[int, bytes] = {}
    for w in (frame.width, 1920, 1280, 960):
        if w > frame.width:
            continue
        h = round(frame.height * w / frame.width) // 2 * 2
        t = time.monotonic()  # current: PIL convert + resize
        img = frame.to_image()
        if img.width != w:
            img = img.resize((w, h))
        b = io.BytesIO()
        img.save(b, "JPEG", quality=88)
        res[f"pil_{w}_ms"] = _ms(t, time.monotonic())
        t = time.monotonic()  # swscale resize + convert in one C pass
        img = frame.reformat(width=w, height=h, format="rgb24").to_image()
        b = io.BytesIO()
        img.save(b, "JPEG", quality=85)
        res[f"sws_{w}_ms"] = _ms(t, time.monotonic())
        res[f"jpeg_{w}_kb"] = round(len(b.getvalue()) / 1024)
        jpegs[w] = b.getvalue()
    return res, jpegs


def _hot(url: str, options: dict, samples: int, settle: float = 3.0) -> tuple[dict, dict[int, bytes]]:
    """Open once, then simulate visits at random points in the GOP."""
    c = av.open(url, options=options, timeout=(10, 10))
    out: dict[str, Any] = {"samples": []}
    jpegs: dict[int, bytes] = {}
    try:
        s = c.streams.video[0]
        ctx = s.codec_context
        ctx.thread_type = "AUTO"
        gop: list[tuple[float, av.Packet]] = []
        start = time.monotonic()
        fire_at = start + settle + random.random() * 2
        demuxed = 0
        for pkt in c.demux(s):
            if not pkt.size:
                continue
            now = time.monotonic()
            demuxed += 1
            if pkt.is_keyframe:
                gop = [(now, pkt)]
            elif gop:
                gop.append((now, pkt))
            if now < fire_at or not gop:
                continue
            # a visit starts now: what the engine does in _replay
            ctx.flush_buffers()
            t = time.monotonic()
            f0 = ctx.decode(gop[0][1])
            t_key = time.monotonic()
            last = None
            for _, p in gop[1:]:
                f = ctx.decode(p)
                if f:
                    last = f[-1]
            t_new = time.monotonic()
            smp = {
                "gop_packets_buffered": len(gop),
                "keyframe_age_ms": _ms(gop[0][0], now),
                "keyframe_decode_ms": _ms(t, t_key),
                "catch_up_decode_ms": _ms(t_key, t_new),
            }
            # steady state: decode cost per live frame
            t = time.monotonic()
            n = 0
            for p2 in c.demux(s):
                if p2.size:
                    ctx.decode(p2)
                    n += 1
                if n >= 10:
                    break
            smp["live_decode_ms_per_frame"] = round((time.monotonic() - t) * 1000 / max(n, 1), 1)
            smp["live_fetch_note"] = "includes waiting for packets"
            out["samples"].append(smp)
            if not jpegs and (last or f0):
                out["encode"], jpegs = _encode_variants(last or f0[-1])
            if len(out["samples"]) >= samples:
                break
            ctx.flush_buffers()
            gop = []
            fire_at = time.monotonic() + 1 + random.random() * 3
        # demux-only cost (what "always connected" costs): 5 s without decoding
        t_cpu, t_wall, n = time.process_time(), time.monotonic(), 0
        for _ in c.demux(s):
            n += 1
            if time.monotonic() - t_wall > 5:
                break
        out["demux_only_cpu_pct"] = round((time.process_time() - t_cpu) / (time.monotonic() - t_wall) * 100, 2)
        out["demux_packets_per_s"] = round(n / (time.monotonic() - t_wall), 1)
    finally:
        c.close()
    return out, jpegs


def _flv_url(rtsp: str) -> str | None:
    u = urlsplit(rtsp)
    if not u.username or not u.hostname:
        return None
    stream = "channel0_main.bcs" if "main" in u.path else "channel0_sub.bcs"
    return (
        f"http://{u.hostname}/flv?port=1935&app=bcs&stream={stream}"
        f"&user={quote(u.username)}&password={quote(u.password or '')}"
    )


async def _ml(hass: HomeAssistant, engine, jpegs: dict[int, bytes], runs: int) -> dict:
    out: dict[str, Any] = {}
    warm = engine.recognizer._warm_jpeg
    if warm:
        t = time.monotonic()
        faces = await engine.recognizer.embedder.faces(warm)
        out["face_crop_first_ms"] = _ms(t, time.monotonic())
        out["face_crop_faces"] = len(faces)
        ts = []
        for _ in range(runs):
            t = time.monotonic()
            await engine.recognizer.embedder.faces(warm)
            ts.append(_ms(t, time.monotonic()))
        out["face_crop_ms"] = ts
    for w, jpeg in jpegs.items():
        ts = []
        for _ in range(runs):
            t = time.monotonic()
            await engine.recognizer.embedder.faces(jpeg)
            ts.append(_ms(t, time.monotonic()))
        out[f"frame_{w}_ms"] = ts
    return out


async def _run(hass: HomeAssistant, call: ServiceCall) -> dict:
    entries = hass.config_entries.async_loaded_entries(DOMAIN)
    if not entries:
        return {"error": "no camera configured"}
    engine = _engine(entries[0])
    url = await async_get_stream_source(hass, engine.camera)
    if not url:
        return {"error": "no stream source"}
    runs = int(call.data.get("runs", 3))
    names = call.data.get("variants", list(VARIANTS))
    res: dict[str, Any] = {"camera": engine.camera, "stream_connected_by_engine": engine.source.stats.connected}

    def safe(fn, *a):
        return _safe(url, fn, *a)

    cold: dict[str, list] = {}
    for name in names:
        cold[name] = [await hass.async_add_executor_job(safe, _cold, url, VARIANTS[name]) for _ in range(runs)]
    if call.data.get("sub", True) and "main" in url:
        sub = url.replace("main", "sub")
        cold["sub_small_probe"] = [
            await hass.async_add_executor_job(safe, _cold, sub, VARIANTS["small_probe"]) for _ in range(runs)
        ]
    if call.data.get("flv", True) and (flv := _flv_url(url)):
        cold["flv_main"] = [
            await hass.async_add_executor_job(safe, _cold, flv, {"analyzeduration": "0", "probesize": "32768"})
            for _ in range(runs)
        ]
        for r in cold["flv_main"]:
            if "error" in r:
                r["error"] = r["error"].replace(flv, "<url>")
    res["cold"] = cold

    hot = await hass.async_add_executor_job(safe, _hot, url, VARIANTS["small_probe"], runs)
    jpegs: dict[int, bytes] = {}
    if isinstance(hot, tuple):
        hot, jpegs = hot
    res["hot"] = hot
    res["ml"] = await _ml(hass, engine, jpegs, runs)
    snaps = []
    for _ in range(runs):
        t = time.monotonic()
        try:
            img = await async_get_image(hass, engine.camera, timeout=10)
            snaps.append({"ms": _ms(t, time.monotonic()), "kb": round(len(img.content) / 1024)})
        except Exception as e:
            snaps.append({"error": type(e).__name__})
    res["snapshot"] = snaps
    path = hass.config.path(".storage", f"{DOMAIN}_benchmark.json")
    await hass.async_add_executor_job(_save, path, res)
    return res


def _save(path: str, res: dict) -> None:
    with open(path, "w") as f:
        json.dump(res, f, indent=1)


def async_register(hass: HomeAssistant) -> None:
    if hass.services.has_service(DOMAIN, "benchmark"):
        return

    async def handle(call: ServiceCall) -> dict:
        if "reolink_enc" in call.data:
            engine = _engine(hass.config_entries.async_loaded_entries(DOMAIN)[0])
            res = await _reolink_enc(hass, engine.camera, call.data["reolink_enc"] or {})
            await hass.async_add_executor_job(_save, hass.config.path(".storage", f"{DOMAIN}_reolink_enc.json"), res)
            return res
        if call.data.get("deep"):
            return await _run2(hass, call)
        return await _run(hass, call)

    hass.services.async_register(DOMAIN, "benchmark", handle, supports_response=SupportsResponse.ONLY)


# ---- round 2: where the time goes -------------------------------------------


def _nal_types(data: bytes) -> list[int]:
    out, i = [], 0
    while len(out) < 6:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0 or j + 3 >= len(data):
            break
        out.append(data[j + 3] & 0x1F)
        i = j + 3
    return out


def _trace(url: str, options: dict, thread_type: str) -> dict:
    import logging

    lines: list[tuple[float, str]] = []

    class H(logging.Handler):
        def emit(self, rec):
            msg = rec.getMessage().strip()
            if any(
                k in msg
                for k in ("RTSP/1.0", "Sending", "line=", "SDP", "method", "PLAY", "DESCRIBE", "SETUP", "OPTIONS")
            ):
                lines.append((time.monotonic(), msg.split("\n")[0][:80]))

    lg = logging.getLogger("libav")
    h = H()
    lg.addHandler(h)
    old = lg.level
    lg.setLevel(logging.DEBUG)
    av.logging.set_level(av.logging.DEBUG)
    t0 = time.monotonic()
    try:
        c = av.open(url, options=options, timeout=(10, 10))
    finally:
        av.logging.set_level(None)
        lg.removeHandler(h)
        lg.setLevel(old)
    t_open = time.monotonic()
    out: dict[str, Any] = {
        "open_ms": _ms(t0, t_open),
        "thread_type": thread_type,
        "rtsp": [f"{_ms(t0, t)} {m}" for t, m in lines if "Authorization" not in m][:24],
    }
    try:
        s = c.streams.video[0]
        ctx = s.codec_context
        ctx.thread_type = thread_type
        first: list = []
        got = None
        for pkt in c.demux(s):
            if not pkt.size:
                continue
            now = time.monotonic()
            if len(first) < 4:
                first.append(
                    {"ms": _ms(t0, now), "key": pkt.is_keyframe, "nal": _nal_types(bytes(pkt)), "bytes": pkt.size}
                )
            frames = ctx.decode(pkt)
            if frames:
                got = {
                    "first_frame_ms": _ms(t0, time.monotonic()),
                    "frame_key": frames[0].key_frame,
                    "packets_fed": None,
                }
                break
            if now - t0 > 12:
                break
        out["first_packets"] = first
        out["first_frame"] = got
    finally:
        c.close()
    return out


def _cpu(url: str, options: dict) -> dict:
    """Demux-only and full-decode cost, measured on this thread (no decoder threads)."""
    c = av.open(url, options=options, timeout=(10, 10))
    try:
        s = c.streams.video[0]
        ctx = s.codec_context
        ctx.thread_type = "NONE"
        it = c.demux(s)
        t_cpu, t_wall, n, bytes_ = time.thread_time(), time.monotonic(), 0, 0
        for p in it:
            n += 1
            bytes_ += p.size or 0
            if time.monotonic() - t_wall > 6:
                break
        wall = time.monotonic() - t_wall
        res = {
            "demux_cpu_pct_of_core": round((time.thread_time() - t_cpu) / wall * 100, 2),
            "mbit_s": round(bytes_ * 8 / wall / 1e6, 2),
            "packets_s": round(n / wall, 1),
        }
        # wait for a keyframe, then decode 6 s
        for p in it:
            if p.is_keyframe:
                ctx.decode(p)
                break
        dec, n = 0.0, 0
        t_wall = time.monotonic()
        for p in it:
            t = time.thread_time()
            n += len(ctx.decode(p))
            dec += time.thread_time() - t
            if time.monotonic() - t_wall > 6:
                break
        wall = time.monotonic() - t_wall
        res["decode_ms_per_frame_1thread"] = round(dec * 1000 / max(n, 1), 1)
        res["decode_cpu_pct_of_core"] = round(dec / wall * 100, 1)
        return res
    finally:
        c.close()


async def _run2(hass: HomeAssistant, call: ServiceCall) -> dict:
    engine = _engine(hass.config_entries.async_loaded_entries(DOMAIN)[0])
    url = await async_get_stream_source(hass, engine.camera)
    opt = VARIANTS["small_probe"]
    res: dict[str, Any] = {}

    def safe(fn, *a):
        return _safe(url, fn, *a)

    res["trace"] = [
        await hass.async_add_executor_job(safe, _trace, url, opt, tt) for tt in ("AUTO", "SLICE", "NONE", "SLICE")
    ]
    res["trace_probe"] = await hass.async_add_executor_job(safe, _trace, url, VARIANTS["current"], "SLICE")
    flv = _flv_url(url)
    if flv:
        for scheme in ("http", "https"):
            u = flv.replace("http://", f"{scheme}://")
            r = await hass.async_add_executor_job(
                safe, _trace, u, {"analyzeduration": "0", "probesize": "32768", "tls_verify": "0"}, "SLICE"
            )
            if "error" in r:
                r["error"] = r["error"].replace(u, "<url>")
            r.pop("rtsp", None)
            res[f"flv_{scheme}"] = r
    res["cpu_main"] = await hass.async_add_executor_job(safe, _cpu, url, opt)
    res["cpu_sub"] = await hass.async_add_executor_job(safe, _cpu, url.replace("main", "sub"), opt)
    path = hass.config.path(".storage", f"{DOMAIN}_benchmark2.json")
    await hass.async_add_executor_job(_save, path, res)
    return res


# ---- Reolink encoder settings (I-frame interval) ----------------------------


async def _reolink_enc(hass: HomeAssistant, camera: str, change: dict) -> dict:
    """Read, and optionally change, the camera's encoder settings through the
    Reolink integration's own connection. `change`: {"mainStream": {"gop": 1}}."""
    import copy

    from homeassistant.helpers import entity_registry as er

    ent = er.async_get(hass).async_get(camera)
    if ent is None or ent.platform != "reolink":
        return {"error": f"{camera} is not a Reolink camera"}
    entry = hass.config_entries.async_get_entry(ent.config_entry_id)
    api = entry.runtime_data.host.api
    channel = int(ent.unique_id.split("_")[1])
    await api.get_state(cmd="GetEnc")
    before = copy.deepcopy(api._enc_settings[channel])
    res = {"channel": channel, "before": before}
    if change:
        enc = copy.deepcopy(before)
        for stream, vals in change.items():
            enc[stream].update(vals)
        await api.send_setting([{"cmd": "SetEnc", "action": 0, "param": {"Enc": enc}}])
        await api.get_state(cmd="GetEnc")
        res["after"] = api._enc_settings[channel]
    return res
