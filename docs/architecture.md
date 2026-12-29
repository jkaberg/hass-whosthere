# Architecture

A visit runs through three stages, each behind a small interface, so other
cameras and other face backends fit without touching the engine.

```
TriggerWatcher -> Capture -> Recognizer -> decision.Session -> events, entities
 (when to look)   (frames)   (faces + closest person)  (names)
```

| Module | Role | Home Assistant? |
|---|---|---|
| `triggers.py` | `TriggerWatcher`: entity state changes to trigger edges | yes |
| `capture.py` | `Capture` protocol; `HACapture` = `stream.FrameSource` on the camera entity + its snapshots | yes |
| `recognition.py` | `Recognizer` protocol; `EmbeddingRecognizer` (`Embedder` + `GallerySource` + local `Gallery`) | no |
| `immich.py` | `ImmichML`: the `Embedder` (detection + embedding per frame) | no |
| `immich_db.py` | `ImmichDB`: the `GallerySource` (named people's stored embeddings) | no |
| `door.py`, `immich_api.py` | optional door album: unnamed faces uploaded to Immich, expired when left unnamed | no |
| `gallery.py`, `decision.py`, `stream.py`, `models.py`, `imaging.py` | matching, decisions, decoding, shared types, crops | no |
| `backend.py` | builds the entry's `Recognizer` by backend type, re-reads the library every 5 min | yes |
| `engine.py` | one per camera: the staged visit and who is in view | yes |
| `backchannel.py`, `talk.py`, `media_player.py` | optional speaker: plays media on the camera's two-way audio over RTSP | yes |

## When to look: triggers

Any entity can trigger, so no camera vendor needs code. A binary sensor gives
an active edge on `on` and an inactive edge on `off` (Reolink person, UniFi
Protect person detected). An event entity is a pulse: an active edge each time
it fires and never an inactive one (UniFi Protect doorbell ring). Role
`visit` starts recognition; role `warmup` prepares the stream and the model.
`is_active(role)` says whether a non-pulse trigger is still on.

## How a visit runs

| Stage | Entered on | Frames to the recognizer |
|---|---|---|
| Idle | start | none; in `always` mode the stream is demuxed (no decoding) and the models are kept loaded |
| 1, armed | a `warmup` trigger (motion) | 2 per second |
| 2, recognising | a `visit` trigger, or a usable face while armed | `fps` (5; 10 with Immich ML on a GPU) while a face in view has no name, 1 per second once all have one; one request in flight per camera |
| back to idle | no trigger on, no face for 3 s (pulse triggers hold for `session_timeout`) | |

`decision.Session` follows each face as a track. With embeddings (and a
`Recognizer.match`) a track is decided on the mean of its last 8 embeddings;
backends that return names only fall back to per-frame votes. The session
also answers who is in view (`present`) and how many faces are clearly nobody
(`unknown_in_view`), which feed `sensor.<camera>_people_in_view`. How the
thresholds were calibrated: [tuning.md](tuning.md).

## What to look at: capture

`HACapture` reads the stream source the camera's own integration provides
(Reolink, UniFi Protect, go2rtc, generic RTSP) and falls back to snapshots.
Its control calls mirror `FrameSource`. A vendor capture is only worth
writing for a camera that pushes its own face crops.

## Who it is: recognizer

The engine calls `Recognizer.recognize(jpeg)` and gets an `Observation`:
every face with its box, detection score and closest `Match` (or none). A
backend also supplies `default_rules` (distances mean different things for
different models), `concurrency` and `warmup()`.

`EmbeddingRecognizer` is for embedding models. The `Embedder` turns frames
into embeddings; the `GallerySource` supplies already-embedded reference faces
of named people from the same model; matching is local in `Gallery`. A backend
that keeps its own face library and returns names (CompreFace, Frigate)
would implement `Recognizer` directly, and must return two candidates per face
so the margin rule still works.

### Immich: a copy of the library, not a sync

Immich stores the embedding of every face in its database (`face_search`),
from the same model its machine-learning service runs: for the same photo the
stored and the live embedding are identical. So the library is read, not
rebuilt:

- `revision()`: newest update ids of faces, people and person groups, audit
  counts and the configured model. A few ms; polled every 5 minutes.
- `faces()`: the newest 40 usable faces (at least 40 px, not hidden, deleted
  or locked) of each named, visible person of one Immich user. About 1 KB per
  face, read in a second or two, only when the revision changed.
- `model()`: Immich's configured face model; the embedder follows it.

The copy is pruned of outliers (wrongly tagged faces), saved to `.storage`
with its model id, and used until the next good read. Matching against the
database on every frame was measured at 300 ms per query against well under
1 ms locally, so it is not done.

The cost is coupling to Immich's internal schema (3.x keys people by
`personGroupId`). All SQL is in `immich_db.py`; setup probes every query, and
a query that breaks after an Immich update raises a repair issue while the
last copy keeps working.

### Door album (optional)

Faces still unnamed at the end of a visit (best frame per face, at most 3
per visit) can be uploaded to an Immich album, archived and tagged with
asset metadata. Naming one in Immich makes it a door face in the library
copy: ranked apart from photos (10 per person), pruned apart, and only
trusted when the person's ordinary photos agree. Unnamed uploads go to
Immich's trash after 7 days. Writes go through the Immich API; the library
is still only read from the database. Details: [door-album.md](door-album.md).

## Configuration

The config entry is the backend: Immich machine learning, the database, and
the Immich user whose people count. Cameras are subentries with their
triggers, motion sensors, response (stream mode), the optional speaker and
tuning; the decision rules default from the backend's model (`IMMICH_RULES`),
and only values that differ from the defaults are stored.

## Not abstracted, on purpose

- `decision.py`: pure and backend-neutral already.
- Outputs: Home Assistant events and entities are the interface.
- Stream decoding: PyAV over the camera's stream source works for every vendor.
- Plugin loading: backends are modules here, listed in `backend.py`.
