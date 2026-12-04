"""FrameSource against a real H.264 file (decodes faster than real time)."""

import time

import av
import numpy as np
import pytest
from whosthere.stream import FrameSource


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("v") / "t.mp4")
    with av.open(path, "w") as out:
        s = out.add_stream("libx264", rate=25, options={"g": "25", "bf": "0"})
        s.width, s.height, s.pix_fmt = 640, 480, "yuv420p"
        for i in range(250):
            img = np.full((480, 640, 3), i % 255, np.uint8)
            img[:, (i * 4) % 640] = 255
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(p)
        for p in s.encode():
            out.mux(p)
    return path


def run(video, busy=lambda: False, fps=50.0, seconds=3.0):
    frames = []
    src = FrameSource("t", lambda f: frames.append(f), busy, max_width=320)
    src.start()
    src.set_url(video)
    src.activate(time.monotonic() + seconds, fps)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and src.stats.emitted < 5:
        time.sleep(0.01)
    src.stop()
    src.join(5)
    assert not src.is_alive()
    return src, frames


def test_first_frame_is_preroll_and_jpeg(video):
    src, frames = run(video)
    assert frames, src.stats
    assert frames[0].jpeg[:3] == b"\xff\xd8\xff"
    assert frames[0].width == 320 and frames[0].height == 240
    assert src.stats.first_frame_ms is not None and src.stats.first_frame_ms < 2000


def _busy_run(video, cycle, seconds=1.0):
    frames = []
    src = FrameSource("t", lambda f: frames.append(f), lambda: True, max_width=320)
    src.set_cycle(cycle)
    src.start()
    src.set_url(video)
    src.activate(time.monotonic() + seconds, 50.0)
    time.sleep(seconds)
    src.stop()
    src.join(5)
    return src, frames


def test_busy_consumer_drops_frames(video):
    # the backend takes longer than the run: nothing but the keyframe replay
    src, frames = _busy_run(video, cycle=60.0)
    assert src.stats.dropped_busy > 0
    assert all(f.preroll for f in frames)


def test_busy_consumer_gets_the_next_frame_when_its_cycle_is_up(video):
    # while the backend is busy the next frame is encoded one cycle after the
    # previous one, so it is ready when the backend returns. The test file
    # decodes far faster than real time, so a zero cycle means "every packet".
    _src, frames = _busy_run(video, cycle=0.0)
    assert [f for f in frames if not f.preroll]


def test_idle_does_not_connect(video):
    src = FrameSource("idle", lambda f: None, lambda: False)
    src.start()
    src.set_url(video)
    time.sleep(0.3)
    assert src.stats.connects == 0
    src.stop()
    src.join(3)
    assert not src.is_alive()


def test_bad_url_backs_off(tmp_path):
    src = FrameSource("bad", lambda f: None, lambda: False)
    src.start()
    src.set_url(str(tmp_path / "missing.mp4"))
    src.keep_connected(time.monotonic() + 5)
    time.sleep(0.5)
    assert src.stats.last_error and "missing" not in src.stats.last_error
    src.stop()
    src.join(5)
    assert not src.is_alive()


def test_hot_replay_emits_keyframe_at_once(video):
    """A visit starting from the buffer emits the buffered keyframe first, then the
    newest frame; with frame threading the keyframe used to come out empty."""
    frames = []
    src = FrameSource("t", frames.append, lambda: False, max_width=320)
    with av.open(video) as c:
        s = c.streams.video[0]
        ctx = s.codec_context
        ctx.thread_type = "AUTO"
        ctx.thread_count = 3
        kctx = av.CodecContext.create(ctx.name, "r")
        kctx.extradata = ctx.extradata
        kctx.thread_type = "NONE"
        gop = []
        for pkt in c.demux(s):  # a keyframe and the packets after it, as buffered live
            if pkt.size and (gop or pkt.is_keyframe):
                gop.append(pkt)
            if len(gop) == 20:
                break
        src._activated_at = time.monotonic()
        src._replay(ctx, kctx, gop, time.monotonic())
    assert [f.preroll for f in frames] == [True, False]
    assert frames[0].jpeg[:3] == b"\xff\xd8\xff"
