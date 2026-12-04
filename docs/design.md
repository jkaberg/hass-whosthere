# Design

The latency budget per step, and how Who's There handles the cases a
doorbell camera runs into. Measurements are from a Reolink D340P doorbell and
Immich machine learning on an i5-9500; details in [latency.md](latency.md).

## Latency budget

| Step | Time |
|---|---|
| Camera AI event → Home Assistant entity (Reolink TCP push) | 0-1.8 s (recordings vs recorder) |
| Motion → first frame (stream connected, `always`) | decoder catch-up, 55-118 ms |
| Trigger → first frame (stream not connected) | RTSP connect + wait for a keyframe, about 2 s with a 1 s GOP; a snapshot (0.4 s) covers it |
| Frame → faces and embeddings (Immich ML, i5-9500) | CPU: 157 ms (277 ms with faces). OpenVINO on the UHD 630: 91 ms (144 ms with faces) |
| Face recognisable → name | CPU at 5 fps: 0.7-0.8 s median, 1.2 s p90. GPU at 10 fps: 0.26-0.30 s median (replayed recordings) |
| Camera person event → name | 4-5 s median: the camera sees a person well before the face is close and frontal |

The doorbell snapshot API (0.7 s per 2560x1920 frame) and polling its AI state
(0.35 s) are too slow to be the main path; the snapshot is only the fallback.

Idle cost: none in `motion` and `trigger` mode. In `always` mode, demuxing one
RTSP stream (no decoding) in Home Assistant's process, about 2 % of one core,
and one Immich request every 4 minutes to keep the face models loaded.

## Edge cases

| Case | Handling |
|---|---|
| Several people in one frame | Immich ML returns every face with its embedding. Faces are followed per track (box overlap, or centre within one face width, seen in the last 2 s), and each track is decided separately, so two people get two names in one visit. When only one of two people is detected in a frame, it stays on its own track: their faces are never averaged together. |
| One name on two faces in a frame | Only the closer face counts for that name in that frame. |
| A face that flips between names | Its last 8 frames are averaged, and the average must be within `max_distance` of one person and `min_margin` ahead of the next. Names-only backends: a lead of `min_frames` votes. |
| Siblings, children, look-alikes | The margin rule rejects close calls. Children change fastest, so the library copy holds each person's newest 40 faces. Published results on children's faces are weaker, so expect more `unknown`. |
| Same name on several Immich people (unmerged) | Matching is per name, not per Immich person, so duplicates do not cancel each other through the margin. |
| Wrongly tagged face in Immich | Faces far from their person's own centre are dropped from the copy and logged, so one wrong tag cannot let a stranger match. |
| Night, infrared (grayscale) | Matching infrared images against colour photos is a known weak spot; the library has colour faces only. Measured on the second set of recordings: infrared faces of household members still matched at 0.52-0.58 with margin 0.16-0.19, and were named. A weak match is left undecided, not named. |
| Small, blurred or turned faces | Ignored below 48 px or a detection score of 0.7; the visit keeps sampling until a usable frame arrives. Older frames drop out of the average, so a face that turns towards the door is named then. |
| Family member turned away | Their average lands between `max_distance` and `unknown_distance` (0.57-0.67 measured): undecided, neither named nor `Unknown`, so "stranger" automations stay quiet. |
| Person never faces the camera | No decision. `Unknown` only for a face whose closest person is beyond `unknown_distance` (strangers measured 0.71-0.84). |
| Second person arrives after the first is named | A new unnamed face sends the rate back to the camera's `fps`. |
| Person leaves and comes back in the same visit | In view again without a second `recognized` event. |
| Photo or screen held to the camera | Not detected (no liveness check). Never unlock on a face alone. |
| Person standing long, doorbell pressed again | The visit runs while a trigger is on or a face is in view, up to 5 minutes; a trigger that stays on longer needs to turn off and on again. |
| Trigger storms (wind, rain, shadows) | Motion only scans at 2 frames per second, and the model warm-up is rate limited (every 120 s at most). A visit without faces ends silently 3 s after motion stops. |
| Immich ML down or slow | Errors are counted; frames are dropped while a request is in flight; no event is published from failures. |
| Immich database unreachable | The last copy of the library (from disk at startup) is used; the change check retries every 5 minutes. |
| Immich update changes its database | The copy cannot be read: a repair issue is raised and the last copy keeps working. |
| Immich's face model changed | Immich re-embeds its library; the copy and the live model follow at the next check. Until Immich is done, expect more `unknown`. |
| Person renamed, merged, hidden or removed in Immich | Reaches Home Assistant at the next check (within 5 minutes). |
| Immich models unloaded (TTL 300 s) | In `always` mode a request every 4 minutes keeps them loaded; otherwise motion loads them. Both use a stored crop of a recognised face, or a camera frame until there is one (that loads detection only). Best: `MACHINE_LEARNING_MODEL_TTL=0` in Immich, so they never unload. |
| Stream drops or fails | Reconnect with backoff (1-30 s); snapshots after 2.5 s without frames. Errors never contain the stream URL. |
| Camera without a device | The camera's entities get their own device. |
| Several cameras | One subentry per camera under the library's entry; they share the copy. |
| Pulse triggers (event entities) | Start recognition at once and hold it for `session_timeout` (10 s), since there is no off edge. |
| Door album: a face nobody could name | Uploaded once per visit (best frame, crop of about three face widths) to the Immich album, archived. Name it in Immich and it joins the library within 5 minutes; unnamed, it goes to Immich's trash after 7 days. |
| Door album: a stranger close to a door face | Not named unless the person's ordinary photos are within `unknown_distance` too; `unknown` is judged on ordinary photos. |
| Door album: API key refused | Uploads pause with a repair issue; recognition is not affected. |
| Home Assistant restart | The library copy and warm-up crop load from disk; the switch state is restored. |
| Shutdown | The stream thread stops; reads time out after 5 s. |

## Limitations

- No liveness check: a photo or a screen held to the camera is treated as a
  face. Never unlock a door on a face alone.
