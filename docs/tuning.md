# Tuning recognition

The defaults are calibrated on real doorbell recordings and should work as is. Change them only after a few days of results, and change one value at a time.

All settings are per camera, under **Settings** > **Devices & services** > **Who's There** > the camera > **Reconfigure**. Only values that differ from the default are stored, so better defaults in a later version still reach the camera.

## How a name is decided

1. Immich detects every face in a frame and turns each one into an embedding (512 numbers describing the face).
2. A face is followed across frames, and the embeddings of its last 8 frames are averaged. Older frames drop out, so a face that was far away or turned at first does not hold the average back once it looks at the door.
3. The average is compared to every named person in Immich. The **distance** to a person is how far the average is from that person's closest face in Immich: 0 is identical, 1 is unrelated.
4. The face gets a name when, at the same time:
   - the closest person is within `max_distance`,
   - the next closest person is at least `min_margin` further away,
   - at least `min_frames` frames are in the average.
5. A face is shown as `Unknown` when, after about a second, it has never come closer to anyone than `unknown_distance`: it is nobody in Immich. What counts is the closest it ever came, not its last frames, so a family member walking off with their back to the door does not turn `Unknown` at the end. A face between `max_distance` and `unknown_distance` is left undecided, neither named nor `Unknown`, since that is usually someone you know who is turned away. That keeps "stranger at the door" automations from firing on family.

Averaging is the important part. A single doorbell frame is noisy: even for the right person the distance is usually 0.66-0.71, because the face is small, seen from above and often turned. Averaging brings the right person down to about 0.33-0.56, while a wrong name never came closer than 0.63.

## Settings

| Setting | Default | What it does |
|---|---|---|
| Max distance (`max_distance`) | 0.58 | How close the averaged face must be to the person. Lower is stricter. |
| Min margin (`min_margin`) | 0.12 | How much closer the best person must be than the next one. Stops look-alikes (siblings) from getting the wrong name. |
| Unknown beyond (`unknown_distance`) | 0.68 | A face whose closest person is further than this is `Unknown`. Between `max_distance` and this, it is undecided. |
| Frames before a name (`min_frames`) | 2 | Frames in the average before a name is published. More is safer and slower. |
| Min face size (`min_face_px`) | 48 | Faces smaller than this (pixels, in the 1920 px wide frame) are ignored. |
| Min face score (`min_face_score`) | 0.7 | Detection confidence below this is ignored (blurred faces, backs of heads). |
| Frames per second (`fps`) | 5 | While a face has no name yet. On a CPU, 5 named faces as fast as 10 with fewer Immich calls. With Immich ML on a GPU (OpenVINO, CUDA), use 10: names about twice as fast at the median. |
| Ring timeout (`session_timeout`) | 10 s | How long a doorbell ring keeps recognition going. Binary sensors (person, visitor) keep it going for as long as they are on. |

### Example values

| Goal | max_distance | min_margin | min_frames | unknown_distance |
|---|---|---|---|---|
| Default | 0.58 | 0.12 | 2 | 0.68 |
| Strict: unlock-adjacent automations (still never on a face alone) | 0.52 | 0.18 | 4 | 0.68 |
| More names: small or turned faces, night | 0.60 | 0.10 | 3 | 0.70 |
| Fewer `Unknown` alerts (visitors you do not care about) | 0.58 | 0.12 | 2 | 0.75 |

Keep `max_distance` at 0.60 or below, and `min_margin` at 0.12 or above. Look-alikes in a family come close: on the recordings a wrong name came as close as 0.50 averaged (two brothers), each time while the person actually there matched clearly closer. The margin is what keeps them apart.

## What the measurements look like

Measured on a front door doorbell (Reolink D340P, 2560x1920 fisheye) against an Immich library. The defaults were set on 30 recordings where the camera saw a person, then checked unchanged on the 30 before them, which include infrared night faces.

| Face | Averaged distance | Margin |
|---|---|---|
| Household member, facing the door | 0.28-0.56 | 0.14-0.42 |
| Household member, infrared at night | 0.52-0.58 | 0.16-0.19 |
| Household member, turned or at dusk | 0.57-0.69 | 0.07-0.16 |
| Not in Immich, or nobody clear (delivery, visitors) | 0.70-0.84 | 0.01-0.12 |
| Closest a wrong name ever came, averaged | 0.502: a sibling, while the person at the door was at 0.43 | |

With the defaults there was no wrong name on any of the 60 recordings, at any frame rate tried. 19 of 23 faces that could be named were named; the others were in view for under a second, or before anything triggered. A name came 0.7-0.8 s (median) after the face was first recognisable and 1.2 s at p90, with Immich machine learning on the CPU at 5 fps. With OpenVINO on the iGPU at 10 fps it was 0.26-0.30 s. In practice that is 3-5 s after the camera's own person event, since faces are only recognisable close to the door. Details in [latency.md](latency.md).

## Tuning from your own results

Every result carries its evidence. On `event.<camera>_face_recognition`:

- `distance`: the averaged distance when the name was published.
- `margin`: how far ahead of the next person it was.
- `frames`: frames seen in the visit.

In the integration's **Download diagnostics**, `history` under each camera shows the last visits with their faces, names and timings.

What to look for:

| You see | Try |
|---|---|
| Someone you know is left undecided, and their `distance` lands just above `max_distance` | Raise `max_distance` by 0.02 at a time, or add `min_frames` so the average gets more frames |
| A wrong name | Lower `max_distance` and raise `min_margin`. Also check the person in Immich: one wrongly tagged face there can pull a stranger in |
| Two siblings swap names | Raise `min_margin` to 0.15-0.2 |
| Names come late | Lower `min_frames` to 2, or raise `fps` if Immich has spare CPU |
| Nothing at night | Check that faces are at least `min_face_px`; IR images make faces darker and smaller to the detector |

Naming more photos of a person in Immich helps more than any threshold. Faces from many angles, and some from a distance, match the doorbell better than portraits.

## Calibrating against your own camera

`tools/` in the repository replays a camera's own recordings through the same pipeline. No labelling is needed: a face belongs to at most one person, so its distance to everyone else shows how close a wrong name can get on your camera.

```
python tools/fetch_clips.py ...         # person recordings from a Reolink camera
python tools/replay.py scan <clips> <ml url>
python tools/accuracy.py calibrate <clips> <gallery.npz>
```

Set `max_distance` well below the "nearest wrong name" it prints.

Face recognition can't tell a face from a photo of one. Never unlock a door on a face alone.
