"""Camera stream reader, in its own thread so Home Assistant's loop never waits.

Idle (connected): demux only, keep the packets since the last keyframe. Nothing
is decoded. Active: decode from that keyframe. The keyframe itself is emitted
at once (the moment just before the trigger), then the reader catches up to
live and emits the newest frame at most `fps` times a second, skipping frames
while the consumer is busy. Disconnected when nothing wants it (mode-dependent).

No Home Assistant imports: unit tested with a local video file.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import io
import logging
import threading
import time

import av

_LOGGER = logging.getLogger(__name__)

MAX_GOP_PACKETS = 600  # cap memory if a camera sends no keyframes
OPEN_TIMEOUT = 5.0
READ_TIMEOUT = 5.0


@dataclass
class Frame:
    jpeg: bytes
    width: int
    height: int
    captured: float  # monotonic time the packet was received
    preroll: bool  # replayed from before activation


@dataclass
class StreamStats:
    connects: int = 0
    connected: bool = False
    last_error: str | None = None
    decoded: int = 0
    emitted: int = 0
    ready: bool = False  # connected with a keyframe buffered: a visit starts hot
    dropped_busy: int = 0
    first_frame_ms: float | None = None  # activation -> first frame emitted
    encode_ms: float | None = None
    extra: dict = field(default_factory=dict)


def _encode(frame: av.VideoFrame, max_width: int) -> tuple[bytes, int, int]:
    # swscale converts and scales in one C pass: ~3x faster than PIL (docs/latency.md)
    w, h = frame.width, frame.height
    if w > max_width:
        w, h = max_width, round(h * max_width / w) // 2 * 2
    img = frame.reformat(width=w, height=h, format="rgb24").to_image()
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue(), img.width, img.height


class FrameSource(threading.Thread):
    """One camera. All public methods are thread-safe and non-blocking."""

    def __init__(
        self,
        name: str,
        on_frame: Callable[[Frame], None],
        is_busy: Callable[[], bool],
        max_width: int = 1920,
        preroll: bool = True,
    ) -> None:
        super().__init__(name=f"whosthere-{name}", daemon=True)
        self._on_frame = on_frame
        self._is_busy = is_busy
        self._max_width = max_width
        # emit the buffered keyframe (up to one GOP old) before the newest frame
        self._preroll = preroll
        self._cond = threading.Condition()
        self._url: str | None = None
        self._connect_until = 0.0
        self._active_until = 0.0
        self._activated_at = 0.0
        self._interval = 0.2
        self._cycle = 0.15  # the consumer's time per frame (set_cycle), to time the next encode
        self._stopping = False
        self.stats = StreamStats()

    # ------------------------------------------------------------ control

    def set_url(self, url: str | None) -> None:
        with self._cond:
            self._url = url
            self._cond.notify()

    def keep_connected(self, until: float) -> None:
        """Stay connected (buffering, not decoding) until this monotonic time."""
        with self._cond:
            self._connect_until = max(self._connect_until, until)
            self._cond.notify()

    def activate(self, until: float, fps: float) -> None:
        """Decode and emit frames until this monotonic time (extends a running one)."""
        with self._cond:
            now = time.monotonic()
            if self._active_until <= now:
                self._activated_at = now
                self.stats.first_frame_ms = None
            self._active_until = max(self._active_until, until)
            self._interval = 1.0 / max(fps, 0.5)
            self._cond.notify()

    def set_cycle(self, seconds: float) -> None:
        """How long the consumer takes per frame: the next frame is encoded
        while the current one is processed, timed to be ready when it is done."""
        self._cycle = seconds

    def deactivate(self) -> None:
        with self._cond:
            self._active_until = 0.0

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify()

    # ------------------------------------------------------------ thread

    def _wanted(self, now: float) -> bool:
        return self._url is not None and (now < self._connect_until or now < self._active_until)

    def run(self) -> None:
        backoff = 1.0
        while True:
            with self._cond:
                while not self._stopping and not self._wanted(time.monotonic()):
                    self._cond.wait(timeout=1.0)
                if self._stopping:
                    return
                url = self._url
            try:
                self._session(url)
                backoff = 1.0
            except Exception as e:
                self.stats.last_error = f"{type(e).__name__}: {e}"[:200].replace(url or "\0", "<url>")
                _LOGGER.warning("%s: stream error %s, retry in %.0fs", self.name, type(e).__name__, backoff)
                with self._cond:
                    self._cond.wait(timeout=backoff)
                backoff = min(backoff * 2, 30.0)
            finally:
                self.stats.connected = False
                self.stats.ready = False

    def _session(self, url: str) -> None:
        container = av.open(
            url,
            # small probe: stream info from the SDP, not from 1.3 s of probing (docs/latency.md)
            options={
                "rtsp_transport": "tcp",
                "fflags": "nobuffer",
                "flags": "low_delay",
                "probesize": "32768",
                "analyzeduration": "0",
            },
            timeout=(OPEN_TIMEOUT, READ_TIMEOUT),
        )
        try:
            stream = container.streams.video[0]
            # packets arrive this often: decisions in this loop happen no finer
            rate = float(stream.average_rate or stream.guessed_rate or 20)
            tick = 1.0 / max(rate, 1.0)
            ctx = stream.codec_context
            ctx.thread_type = "AUTO"
            # each frame thread holds back one frame: 3 threads keep the newest
            # frame at most 2 frames behind while catching up 3x faster
            ctx.thread_count = 3
            # frame threading holds the first frames back, so the buffered
            # keyframe is decoded on its own single-threaded decoder
            kctx = av.CodecContext.create(ctx.name, "r")
            if ctx.extradata:
                kctx.extradata = ctx.extradata
            kctx.thread_type = "NONE"
            self.stats.connects += 1
            self.stats.connected = True
            self.stats.last_error = None
            gop: list[av.Packet] = []
            decoding = False
            last_emit = 0.0
            for pkt in container.demux(stream):
                if self._stopping or self._url != url:
                    return
                if not pkt.size:
                    continue
                now = time.monotonic()
                if pkt.is_keyframe:
                    gop = [pkt]
                    self.stats.ready = True
                elif gop:
                    gop.append(pkt)
                    if len(gop) > MAX_GOP_PACKETS:
                        gop = []
                active = now < self._active_until
                if active and not decoding:
                    if not gop:
                        continue  # wait for a keyframe
                    decoding = True
                    last_emit = self._replay(ctx, kctx, gop, now)
                    continue
                if active:
                    frames = self._decode(ctx, pkt)
                    if frames and now - last_emit >= self._interval:
                        if not self._is_busy():
                            self._emit(frames[-1], now, preroll=False)
                            last_emit = now
                        elif now >= last_emit + self._cycle - tick:
                            # The backend is busy with the frame encoded at last_emit,
                            # and returns about one cycle after that encode started:
                            # encode the next one now, a packet early so it is never
                            # late, and the consumer sends it the moment the request
                            # returns. Still one encode per frame sent.
                            self._emit(frames[-1], now, preroll=False)
                            last_emit = now
                        else:
                            self.stats.dropped_busy += 1
                    continue
                if decoding:
                    decoding = False
                    ctx.flush_buffers()
                if now >= self._connect_until:
                    return  # nothing wants the stream any more
        finally:
            container.close()

    def _replay(self, ctx, kctx, gop: list, now: float) -> float:
        """Decode the buffered GOP: emit its keyframe at once, then the newest frame."""
        kctx.flush_buffers()
        first = (self._decode(kctx, gop[0]) or self._decode(kctx, None)) if self._preroll else None
        if first:
            self._emit(first[-1], now, preroll=True)
        ctx.flush_buffers()
        last = None
        for p in gop:
            f = self._decode(ctx, p)
            if f:
                last = f[-1]
        if last is not None and not self._is_busy():
            self._emit(last, time.monotonic(), preroll=False)
        return time.monotonic()

    def _decode(self, ctx, pkt) -> list:
        try:
            frames = ctx.decode(pkt)
        except (av.error.InvalidDataError, av.error.EOFError):
            return []
        self.stats.decoded += len(frames)
        return frames

    def _emit(self, frame, captured: float, preroll: bool) -> None:
        t = time.monotonic()
        jpeg, w, h = _encode(frame, self._max_width)
        self.stats.encode_ms = (time.monotonic() - t) * 1000
        if self.stats.first_frame_ms is None:
            self.stats.first_frame_ms = (time.monotonic() - self._activated_at) * 1000
        self.stats.emitted += 1
        self._on_frame(Frame(jpeg, w, h, captured, preroll))
