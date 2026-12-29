# Latency

What each step of a visit costs, and how the defaults were chosen. Measured on
a Reolink D340P doorbell (main stream H.264 2560x1920, 20 fps) from Home
Assistant 2026.11.3 on an i5-9500, with Immich machine learning 3.4.2.

## Summary

Immich machine learning with OpenVINO on the UHD 630, camera at 10 fps, one
request in flight, **Instant** response, models never unloaded. Live numbers
are from button visits in Home Assistant, the rest from replaying 60
recordings with these timings.

| Step | Time |
|---|---|
| Motion or trigger → newest frame (stream connected) | 80 ms (live) |
| Frame → faces and names (Immich 103 ms per request from HA, encode hidden behind it) | 135-140 ms per frame (live); first result from idle 225-320 ms |
| Face recognisable → name on `people_in_view` | 0.26-0.30 s median, 0.4-1.6 s p90 (replayed) |
| Camera's person event → name | 3-4 s median: faces are only recognisable close to the door |

With Immich machine learning on the CPU at 5 fps, face recognisable → name is
0.7-0.8 s median and 1.2 s p90.

Idle cost is about 2 % of one core for the connected stream. Immich keeps its
models loaded, about 630 MiB.

Not measured: the camera's own delay from light to RTSP frame.

## Measuring

The `whosthere.benchmark` service (`bench.py`) measures the stream and Immich
steps on your own camera. Only administrators can call it, and it is only
registered when Who's There loads with debug logging on: enable debug logging, then reload the entry. Figures below
are 3 runs per row unless noted.

## Stream

### Cold start (stream not connected)

| Step | Time | Notes |
|---|---|---|
| RTSP DESCRIBE answered | 0.04 s | The camera answers at once |
| `av.open` returns, FFmpeg default probing | 3.3-3.6 s | Stream info probing costs about 1.3 s |
| `av.open` returns, `probesize=32768, analyzeduration=0` | 1.7-2.2 s | |
| First packets | Right after open | P-frames, not a keyframe |
| **First keyframe, GOP 2 s** | **4.0 s** | Camera side, the dominant cost |
| **First keyframe, GOP 1 s** | **1.9-2.0 s** | |
| Keyframe decode | 13 ms | One thread |
| Sub stream first keyframe | 5.9-8.0 s | GOP 4 s, 640x480: worse on both counts |
| HTTP-FLV | Fails | Not offered on this 5 MP model |
| **Camera snapshot** | **0.31-0.52 s** | 386 KB full frame |

The camera starts each RTSP session mid-GOP, so the first decodable frame
arrives one to two GOPs after connecting. Trimming FFmpeg probing only moves
the wait from `av.open` to the demux loop. With a 2 s GOP it saves nothing;
with a 1 s GOP it saves 0.5-1.0 s.

A snapshot is therefore fetched at the start of every cold visit, in parallel
with the stream, and wins.

### Hot start (stream already connected, demux only)

| Step | Time |
|---|---|
| Buffered keyframe age when a visit starts | 0.8-1.8 s with a 2 s GOP, 0.2-0.4 s with 1 s |
| Catch-up decode to the newest frame (17-38 packets, 3 threads) | 55-118 ms |
| Catch-up single-threaded | About 13 ms per packet (up to 0.5 s) |

The decoder is capped at 3 threads, since each frame thread holds one frame
back. The buffered keyframe is decoded separately so it is never lost, however
on the recordings it didn't change any result: it is usually older than the
person's arrival.

### Cost of keeping the stream open

| | CPU (one core) | Network |
|---|---|---|
| Main stream, demux only | 2.3 % | 4.3 Mbit/s |
| Main stream, full decode at 20 fps | 26 % | |
| Sub stream, demux only | 0.5 % | 0.24 Mbit/s |

## Per frame

| Step | Time |
|---|---|
| JPEG encode at 1920 px, PIL | 97 ms |
| JPEG encode at 1920 / 1280 px, swscale (used) | 26-38 / 15 ms |
| Immich machine learning, 1920 / 1280 / 960 px frame (CPU) | 154 / 148 / 145 ms |
| Immich machine learning, first call after its models unloaded | 1.0-1.7 s |

Immich's time doesn't depend on frame size, since detection runs at a fixed
input size. Frame size only matters for face detail and encode time.

## Optimisations

| Change | Before | After |
|---|---|---|
| Snapshot at the start of a cold visit | First result 3.4 s | 0.70 s (snapshot 0.36 s) |
| Stream kept connected (**Instant**), demux only | Every visit cold | First frame 0.08 s, first result 0.34 s |
| Doorbell GOP from 2 s to 1 s (camera setting) | First keyframe 4.0 s | 1.9-2.0 s |
| Encode with swscale | 97 ms per frame | 26-38 ms |
| `MACHINE_LEARNING_MODEL_TTL=0` in Immich | 1.0-1.7 s reload after 5 idle minutes | None |
| Immich machine learning with OpenVINO on the iGPU | 157 ms per frame | 91 ms |

Rejected: the sub stream (slower GOP), HTTP-FLV (not supported on this
camera) and go2rtc (no GOP cache upstream, same as keeping the stream open
here).

## End to end on recordings

The camera's own person recordings were replayed through the pipeline
(`tools/fetch_clips.py`, `tools/replay.py`, `tools/sim.py`): 30 front door
clips, each starting about 10 s before the camera's person event, with the
motion and person times Home Assistant recorded. Every frame at 10 fps was
sent to Immich once, one request at a time, so the measured time is real.
Each policy is then replayed over those results with the measured encode and
Immich time per frame, and the measured cost of two requests in flight
(157 ms alone, 231 ms each with two: 1.3x the throughput).

Delay is counted from the earliest moment a name could be decided (every
frame, no Immich delay) to when the policy publishes it.

| Pipeline | Names (of 6) | Median | p90 | Immich calls | Wrong names |
|---|---|---|---|---|---|
| Per-frame rule (0.5), version 0.1 | 0 | | | 1675 | 0 |
| Averaged rules, version 0.1 pipeline | 3 | 1.40 s | 1.53 s | 1568 | 0 |
| Staged, 10 fps | 4 | 0.88 s | 1.39 s | 3323 | 0 |
| **Staged, 5 fps** | **5** | **0.88 s** | **1.37 s** | 2411 | 0 |
| Staged, 5 fps, motion stage at 1 fps | 5 | 0.88 s | 1.37 s | 2226 | 0 |
| Staged, 5 fps, one request at a time | 5 | 1.20 s | 1.60 s | 2298 | 0 |
| Staged, 3 fps | 3 | 1.40 s | 2.49 s | 1601 | 0 |
| Staged, without the motion stage | 5 | 1.27 s | 1.77 s | 2954 | 0 |

- Accuracy, not the pipeline, held back the per-frame rule. Single doorbell
  frames are 0.66-0.71 from the right person, so a 0.5 rule names nobody.
  Averaging a face's last 8 frames fixes that ([tuning.md](tuning.md)).
- The motion stage saves about 0.4 s: a face seen while only motion is on
  starts recognition without waiting for the camera's person event.
- On a CPU, 10 fps is no faster than 5. Two requests in flight slow each other
  down, and frames pile up behind them.
- Names arrive 4-5 s after the camera's person event (median), since the
  camera reports a person well before the face is close and frontal. The
  pipeline adds about 0.9 s of that.

### Holdout

The defaults were then replayed unchanged on the 30 recordings before those,
including infrared night faces. No wrong names. This replay found a tracking
bug, fixed in `decision._near`: when only one of two people side by side was
detected in a frame, it could join the other's track and the average mixed two
faces. The first set didn't change.

On both sets one request in flight per camera beat two, since each frame comes
back sooner without a second request competing for the CPU.

| Policy | Set 1: names, p50 / p90 | Holdout: names, p50 / p90 |
|---|---|---|
| 2 in flight, motion stage 1 fps | 5/6, 0.89 / 1.37 s | 13/17, 0.94 / 2.54 s |
| **1 in flight, motion stage 2 fps (default)** | **5/6, 0.72 / 1.23 s** | **14/17, 0.82 / 1.16 s** |
| 1 in flight, motion stage 1 fps | 5/6, 0.72 / 1.22 s | 13/17, 0.82 / 1.64 s |

The remaining misses are faces nothing looked for: in view before the
camera's person event while the motion sensor never fired, or in view for
under a second.

### OpenVINO on the iGPU

Immich machine learning on the `release-openvino` image, same host (`/dev/dri`
passed through, only the image tag changed).

| | CPU | OpenVINO, UHD 630 |
|---|---|---|
| Frame, no face | 157 ms | 91 ms |
| Frame with faces | 277 ms | 144 ms |
| Two requests in flight, each | 231 ms | 164 ms (no throughput gain) |
| First call, models not loaded | 1.0-1.7 s | 11.6 s the first time (compile), 1.1 s after (cached in `/cache`) |
| Memory | | 630 MiB |

Embeddings differ from the CPU ones by 0.0007 in cosine distance (median,
0.012 at most), so a library embedded on the CPU and the calibrated thresholds
stay valid. Replayed with GPU timings, 10 fps names faces about twice as fast
at the median as 5 fps (0.36-0.65 s vs 0.71-0.75 s) for 45 % more requests.
On the CPU 10 fps gains nothing, so the default stays at 5 and the docs
recommend 10 with a GPU.

## Encoding behind the backend call, no pre-roll

Each frame used to be encoded (40-60 ms at 2560 px) only after the previous
request returned. Now the stream thread encodes the next frame while the
backend works, timed by the measured request time (`FrameSource.set_cycle`),
and the engine sends it the moment the request returns. Replayed with GPU
timings the median face-to-name went from 0.36/0.65 s to 0.26/0.30 s (set 1 /
holdout), with one more face named. Live, a 10 s visit went from 64 to 72-74
frames: a request from inside Home Assistant takes 103 ms, the cycle 135-140
ms. The rest is the stream thread and Home Assistant's event loop sharing one
Python interpreter; encoding in a separate process would win back about 30 ms.

The buffered keyframe (pre-roll) is no longer sent first: it is up to one GOP
(1 s) old and made the newest frame wait a cycle, and the replays never showed
it naming anyone sooner. The first result is now for the newest frame:
225-320 ms after a button press from idle, since the decoder first catches up
from the keyframe. When motion came first the decoder is already running.

## Through the integration

A second session replayed the 50 newest person recordings through the real
integration: a throwaway Home Assistant, the actual engine and Immich ML on
the iGPU, each clip streamed at 1x over RTSP (go2rtc, re-encoded to 1920x1440,
20 fps, GOP 1 s), Instant mode at 10 fps, the trigger on at each clip's start.

- Every name it published (12) is the name the every-frame reference run
  gives: no wrong and no extra names. The 5 names it did not publish were all
  Jonas on borderline tracks (0.57-0.62 averaged, margin about 0.12), where
  frame sampling and the re-encode decide.
- Its timings are counted from the stand-in trigger, which goes on a few
  hundred ms after the clip starts, so they carry an unknown fixed offset and
  give no absolute latency. Relative to the reference, 11 of 12 names landed
  within about ±0.4 s of each other.
- It showed a real issue, fixed since: a household member left undecided could
  end the visit as `unknown` when their last frames (walking off) drifted past
  `unknown_distance`. A face is now unknown only if it never came closer than
  that to anyone.

