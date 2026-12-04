# Door album

The door album is optional and off by default. Faces the camera saw but could
not name are uploaded to an Immich album, archived so they stay out of the
timeline. Name one in Immich and it joins the library copy at the next check,
so the library learns the door's own conditions: infrared at night, the lens,
the angle and the light. Unnamed uploads expire.

Immich's behaviour described below is taken from the Immich server source
(3.4, `person.service.ts`, `duplicate.repository.ts` and the OpenAPI spec) and
verified end to end against Immich 3.4.2.

## Why

The library is built from ordinary photos: colour, frontal, daylight. A door
camera at night sees none of that, and matching infrared against colour is the
known weak spot (see [design.md](design.md)). Outlier pruning can't add what
isn't there. Faces from the door itself are the most useful references
available, and Immich already has a good UI for naming faces.

Only faces the engine could not name are sent: undecided (closest person
between `max_distance` and `unknown_distance`, typically family turned away or
at night) and unknown (nobody close). Uploads taper off as the library
improves.

## How it works

```
visit ends -> pick 1 frame per undecided/unknown face -> upload (archived, tagged)
           -> Immich: thumbnail, face detection, recognition
           -> you name the face in Immich
           -> revision() changes -> faces() reads it -> library copy (capped, pruned)
daily      -> expired unnamed uploads -> Immich trash
```

The library is still read from Immich's database. Writes go through the Immich
API only (upload, album, delete), never SQL, and no photo is re-embedded.

## Setup

After choosing the Immich user, setup asks whether to collect door faces.
Every setting can be changed later under **Reconfigure**.

| Setting | Default | Notes |
|---|---|---|
| Collect unnamed faces in an Immich album | off | The opt-in |
| Immich server URL | `http://immich-server:2283` | The Immich server, not the machine learning URL |
| API key | none | Permissions: `asset.upload`, `asset.delete`, `album.read`, `album.create`, `albumAsset.create`, `user.read` |
| Album name | `Who is there?` | Found by name or created; its id is stored |
| Keep out of the timeline (archive) | on | Off puts the photos in the timeline, where recurring faces can form new people on their own |
| Which faces | undecided and unknown | Or undecided only. Family at night can land beyond `unknown_distance`, so undecided only misses the main case |
| What to upload | the whole frame | Or a crop of about three face widths, which Immich often finds no face in |
| Delete unnamed photos after (days) | 7 | 0 keeps them. Named or favourited photos are always kept |
| Uploads per camera per hour | 20 | Limits busy street-facing cameras |
| Door faces per person in the library | 10 | On top of the 40 photo faces |

Each camera has **Send unnamed faces to the door album**, on by default once
the album is enabled.

Setup checks that the server answers and runs Immich 3.x, that the key belongs
to the chosen Immich user (otherwise faces land under another owner and never
reach the library), and that the album can be found or created. Upload and
delete permissions can't be tested without side effects, so a refusal on
first use raises a repair issue instead.

## How Immich handles an archived upload

| Question | Immich behaviour | Consequence |
|---|---|---|
| Are faces detected on archived assets? | Yes, only `hidden` is skipped | Archiving works |
| Can an archived face start a new person? | No. A new person needs a "core" face: at least `minFaces` (3) neighbours and visibility `timeline` | Strangers never pile up on the People page. A new visitor you want named is named on the photo itself |
| Can it join an existing person? | Yes: deferred, then assigned to the nearest face with a person within `maxDistance` (0.5) | Family faces close to the library are assigned automatically, so check them |
| A face that only matched itself | Skipped; the nightly job retries unassigned faces | Distant infrared faces stay unassigned until named on the photo |
| Duplicate detection | Includes archived assets | Crops from different visits rarely fall inside its threshold |
| Upload fields (3.x) | `assetData`, `fileCreatedAt`, `fileModifiedAt`, `filename`, `visibility`, `metadata` | Uploads are tagged with asset metadata, key `whosthere` |
| Manual vs automatic face assignment | Not recorded | Retention and pruning can't tell a face you named from one Immich assigned |

Archived assets stay out of the timeline, memories and the map. They show in
the album, the archive view, search, and on a person's page once named.

## Design decisions

**The whole frame, not a crop (default).** On 66 unnamed door faces, Immich's
detector found the face in every whole frame (scaled to its 1440 px preview),
but in only 29 crops of three face widths, 42 of seven, and 45 of a
full-resolution 1440 px window: on a door face that fills more of the image it
scores 0.3-0.68, under its 0.7 cutoff. A face Immich does not detect can only
be drawn by hand, and a hand-drawn face has no embedding, so it never reaches
the library. Immich measures faces on the preview, where a 1920 px frame is
shrunk to 75 %, so door faces are accepted from 32 px instead of 40.

**The sharpest good sighting.** Detection score and face size say nothing
about motion blur: on the same 66 faces, the highest score x size frame was at
the median only 55 % as sharp as the sharpest usable one, and under half as
sharp in 41 % of them. Each unnamed face keeps its 12 best sightings (only
references to frames the engine already has), and the album uploads the
sharpest of those within half of the best score x size, by the variance of the
Laplacian over the face, weighted down by up to half towards the corners,
where the fisheye stretches faces most (a heuristic, not yet measured on
recognition). This runs in the album's queue, not in recognition.

**Each upload records how it was judged.** The metadata holds `sharpness`,
`off_centre` (0 centre, 1 a corner) and `face_px`, so camera settings
(exposure, bitrate, HDR, IR brightness) can be compared on real visits:
change one, then compare the uploads before and after.

**One frame per face per visit.** Taken while the track was undecided or
unknown. It is chosen at the end
of the visit from the track's final state, so a face named later in the same
visit is not sent. Two faces in one frame give two crops.

**Tagged by asset metadata, not album membership.** Key `whosthere`, value
`{entry, camera, kind, distance, sharpness, off_centre, face_px}`. Removing a photo from the album doesn't
hide it from retention or the cap, and two Home Assistant instances on one
Immich user only touch their own uploads.

**Separate quotas in the library.** Uploads are always the newest assets, so
with a single "newest 40" rank door faces would push out a person's photo
faces and hurt daytime matching. Photos and door faces are ranked separately:
40 + 10.

**Door faces alternate night and day.** Within the 10, the newest night face
comes first, then the newest day face, then the next of each, so a run of
daytime visits can't push every infrared face out (and the other way round
in winter). When one kind runs out, the other fills the quota. Night is a
colourless frame, read in the query from the thumbhash Immich stores for every
asset: no new upload metadata, and photos uploaded before this change are
covered too. On 85 door frames it picked out the 7 infrared ones exactly; grey
winter daylight still has measurable colour. A photo still waiting for its
thumbnail has no thumbhash yet and counts as day.

**Named photos are kept.** A named door photo is never trashed, even when it
falls outside the 10 in use: it is the only door face with a checked name, so
it is what thresholds get re-measured on after a camera change, and Immich
re-embeds it when its face model changes. Archived, they stay out of the
timeline. A cap that trashes named photos beyond what the library uses can
follow if the album grows; it should follow this same night/day ranking.

**Separate pruning pools.** Pruning drops faces far from the person's own
centre. Infrared door faces sit far from a colour-photo centre, so pruned
together they would be removed, which are exactly the faces wanted. Each pool
is pruned against its own centre, and a pool of 3 or fewer is kept whole.

**Retention through Immich's trash.** Daily and at startup, tagged assets
older than the retention period, with no named face and not favourited, are
deleted with `force: false`. They stay in Immich's trash (30 days by default)
before they are gone for good. With the trash turned off in Immich, deletion
is immediate.

**Door faces only count when the photos agree.** A match carries two extra
distances: to the name's closest ordinary photo, and to anyone's. A name is
only given when that person's photos are within `unknown_distance` too
(`decision.Session.accepts`), and a face is only `Unknown` when every person's
photos are beyond it. A person with door faces only (a visitor named on a door
photo) is judged on those.

**Uploads never block recognition.** One queue per backend, shared by all
cameras, runs after the visit ends. A failed upload is retried a few times,
then dropped and counted. Nothing is written to disk.

## Validation

Two crops of undecided door faces were uploaded through the API against
Immich 3.4.2, then deleted.

| Check | Result |
|---|---|
| Upload with `visibility: archive` and `metadata` | Works; the metadata is readable in `asset_metadata` |
| Album created with assets | Works |
| Faces detected | Both, within 5 s |
| Preview scaling | None: crops under 1440 px keep their size (faces of 320 and 370 px) |
| Stored vs live embedding | 0.026 and 0.062 apart (cropping and re-encoding), small next to Immich's 0.5 rule |
| Immich assignment | The daylight face (0.574 from the library) was assigned to the right person; the evening one (0.655) stayed unassigned |
| Delete (`force: true`) and album delete | Works; the faces leave the library query at once |

Adding that one door face to the person's references and replaying 81 door
tracks (26 November to 4 December) showed both sides of the feature:

- **Gain:** six of that person's undecided tracks moved below 0.5 with margins
  above 0.2, for example 0.660 to 0.482, and 0.600 to 0.402 in the dark.
- **Pull:** the same face moved other door tracks 0.1-0.2 towards that person,
  including likely strangers (0.776 to 0.577). None crossed 0.5 with the
  margin, however a door face carries the door (lens, light, hats), not only
  the person.

Strangers have no door faces of their own, so they drift towards whoever has.
That is what the photo safeguard above is for.

### Through the integration (4 December)

The 50 latest door recordings were replayed as a live RTSP stream into the
real integration (engine, Immich ML, decision rules, door album), first with
no door faces and then with 8 door faces named from that run's uploads.

| | No door faces | 8 named door faces |
|---|---|---|
| Recordings with a name | 12 | 14 |
| Wrong names | 0 | 0 |
| Newly named | | Jonas in 3 (0.40-0.45), Markus in 2 |
| No longer named | | Jonas (0.54) and Sofie (0.52), one recording each |
| Uploads where Immich found a face | 9 of 20 | 11 of 33 |

**Door faces are not validated yet.** The door faces came from the same
recordings that were replayed, so the gains are inflated. The two losses
happened despite that. A likely cause is the camera's own look in every door
face (angle, fisheye, infrared), which brings all door tracks closer to
everyone's door faces and shrinks the margins between household members. A
fair test uses door faces from other recordings than the ones replayed, and
checks whether the margin between household members shrinks. Until then the
album stays off by default.

Most uploads had no face Immich could detect: on these crops its detector
scores most faces 0.3-0.68, under Immich's 0.7 cutoff, while the same faces
scored at least 0.7 in the full frame. Those photos can't be named.

## Risks

| Risk | Mitigation |
|---|---|
| Stores strangers' faces (couriers, neighbours, children) | Off by default, 7-day expiry, a crop instead of the street, and setup says so. A camera covering a public path is the owner's legal responsibility |
| A wrong name reinforces itself | Only unnamed faces are sent; per-person cap; per-pool pruning. Immich only assigns automatically within 0.5, stricter than `max_distance` |
| More references raise false matches, especially in infrared | The margin rule still applies, and door faces only count when the photos agree. Measure with `tools/accuracy.py` on night recordings |
| Door faces pull strangers towards their person | The photo safeguard: a name needs the photos within `unknown_distance`, and `Unknown` is judged on photos |
| A second credential and the Immich API as a dependency | Recognition never depends on it: a refused key pauses uploads and raises a repair issue |
| Load on Immich machine learning (detection, CLIP and OCR per upload) | Small crops, at most 20 per camera per hour, only after the visit |

## Alternatives considered

| Alternative | Why not |
|---|---|
| Keep door faces in Home Assistant and name them there | A second library and a labelling UI to build, Immich already has both |
| Write faces into Immich's database | The library stays read-only, and it would bypass Immich's jobs |
| The Home Assistant Immich integration's upload action | No control over visibility, metadata or deletion |
| A separate Immich user, or a cluster group | The library reads one user's people, so names would live in another account |
| `locked` visibility | The library skips locked faces, and Immich hides them from naming |

## Edge cases

| Case | Handling |
|---|---|
| Family member at night, beyond `unknown_distance` | Uploaded as unknown, usually not assigned by Immich (too far). Name it on the photo |
| Same courier every day | One face per visit; archived, so never becomes a person; expires |
| A visitor you want recognised | Name the face on one photo, it joins the library at the next check |
| Two unnamed people in one frame | Two crops, two uploads |
| Face named later in the same visit | Not uploaded |
| Face below 48 px or detection score 0.7 | Never a candidate |
| Photo or screen held to the camera | Uploaded like any face, harmless unless named |
| Immich assigns the face to the wrong person | It enters the door pool; pruning and the cap limit the effect. Fix it in Immich and it leaves at the next check |
| An upload is unarchived | Still tagged, so the cap and retention apply; it shows in the timeline |
| An upload is moved to the locked folder | Its faces leave the library (locked faces are skipped) |
| An upload is removed from the album | Still tagged, still expires unless named or favourited |
| Album deleted in Immich | Found by name or recreated at the next upload |
| Album renamed in reconfigure | The new name is found or created; old photos stay where they are |
| API key revoked or missing a permission | Uploads pause with a repair issue; recognition is unaffected |
| Key belongs to another Immich user | Rejected at setup |
| Immich server down | Retried a few times, then dropped and counted |
| Storage quota reached | Upload refused, repair issue raised |
| Same image uploaded twice | Immich reports a duplicate by checksum, treated as done |
| Immich face model changed | Immich re-embeds the door photos as well, nothing to do |
| Busy camera facing a street | Hourly cap, or turn it off for that camera |
| Several cameras | One album; the camera is in the metadata and the filename |
| Two Home Assistant instances, one Immich user | Retention and the cap only touch uploads with their own entry id |
| Integration removed | Photos stay in Immich and are no longer deleted |
| Retention set to 0 | Nothing expires |
| Retention interrupted by a restart | Runs again at startup; deletion is idempotent |
| Immich trash disabled | Deletion is permanent, and setup says so |
| Immich older than 3.x | Rejected at setup |

## Limitations

- The defaults have not yet been measured against labelled door faces. Faces
  named in the album become those labels over time; until then the photo
  safeguard is the cautious default, and it can be loosened once there is
  enough data to measure it on.
- Immich doesn't record whether a face was named by hand or assigned
  automatically, so both are treated the same.
