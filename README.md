![Who's There](https://raw.githubusercontent.com/jkaberg/hass-whosthere/main/docs/images/brand/logo.png#gh-light-mode-only)
![Who's There](https://raw.githubusercontent.com/jkaberg/hass-whosthere/main/docs/images/brand/dark_logo.png#gh-dark-mode-only)

[![HACS: custom](https://img.shields.io/badge/HACS-custom-41BDF5.svg)](https://hacs.xyz/docs/faq/custom_repositories/)
[![Home Assistant 2026.1 or newer](https://img.shields.io/badge/Home%20Assistant-2026.1%2B-18BCF2.svg)](https://www.home-assistant.io/)
[![Immich 3.x](https://img.shields.io/badge/Immich-3.x-4250AF.svg)](https://immich.app)
[![Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/jkaberg)

Face recognition for Home Assistant, using the people you've already named in [Immich](https://immich.app). Who's There shows who is in front of a camera right now: their names, or `Unknown` for a face that isn't in your library.

Nothing to enroll: name someone in Immich and the camera knows them within five minutes.

## What it does

- Reads named faces from Immich's database (read-only) and embeds camera frames with the same model through Immich machine learning.
- Idles until motion. While motion is on it looks for faces twice a second. A face, the camera's person detection or the doorbell starts recognition at 5 frames a second (10 with Immich ML on a GPU), until everyone in view has a name.
- Averages each face over its frames, and names it only when the average is clearly closer to one person than to anyone else. Defaults are calibrated on real doorbell recordings: no wrong names, a name about a second after the face is recognisable.
- Works with any camera Home Assistant can stream, and any binary sensor or event entity as a trigger.
- Gives you a "people in view" sensor, events, the last face crop and a button to start recognition by hand.

## Requirements

- Home Assistant 2026.1 or newer.
- Immich 3.x, with its Postgres (port 5432) and machine learning (port 3003) reachable from Home Assistant. In Docker, put Home Assistant on Immich's network; the database service is called `database`.
- A database user that can read Immich's tables. Immich's own user works, however a read-only one is better:

  ```sql
  CREATE ROLE whosthere LOGIN PASSWORD '...';
  GRANT SELECT ON person, person_group, asset_face, face_search, asset,
    "user", system_metadata, asset_face_audit, person_audit TO whosthere;
  ```

- Recommended: `MACHINE_LEARNING_MODEL_TTL=0` on Immich machine learning, so the face models never unload and the first face after a quiet hour isn't a second late. Add `MACHINE_LEARNING_PRELOAD__FACIAL_RECOGNITION__DETECTION=buffalo_l` and `..._RECOGNITION=buffalo_l` to have them loaded at start.
- Optional: Immich machine learning on a GPU. On an Intel iGPU the `release-openvino` image halves the time per frame (157 to 91 ms on a UHD 630); set the camera's frames per second to 10 then.
- A camera with a stream (RTSP), and something that turns on when a person is there: a person sensor or a doorbell event. Reolink has `Person` and `Visitor`, UniFi Protect has `Person detected` and the doorbell event.

> [!NOTE]
> Database access is needed because Immich's API has no way to match a face against the library, so the integration reads Immich's tables directly. That ties it to Immich's internal schema, which can change between releases. [immich-app/immich#33849](https://github.com/immich-app/immich/pull/33849) adds a face search endpoint. Once that is in an Immich release, the database access goes away and an API key is enough.

## Installation

### HACS

[![Open your Home Assistant instance and open Who's There in HACS.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=jkaberg&repository=hass-whosthere&category=integration)

1. Select the button above. Or open **HACS**, open the menu at the top right, and select **Custom repositories**.
2. If HACS asks, add `https://github.com/jkaberg/hass-whosthere` as type **Integration**.
3. Select **Who's There**, then **Download**.
4. Restart Home Assistant.

### Manual

1. Download the source code (zip) from the latest [release](https://github.com/jkaberg/hass-whosthere/releases) and unpack it.
2. Copy `custom_components/whosthere/` into the `custom_components/` folder of your Home Assistant configuration. Create the folder if it's missing.
3. Restart Home Assistant.

A manual install doesn't update itself. Repeat these steps for every release.

## Setup

[![Open your Home Assistant instance and start setting up Who's There.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=whosthere)

1. Select the button above. Or go to **Settings** > **Devices & services**, select **Add integration**, and search for **Who's There**.
2. Enter the Immich machine learning URL and the database connection.
3. Pick the Immich user whose named people to recognise. This is only asked when more than one user has named people.

The library copy is the newest 40 usable faces of each named person, read in a second or two. A change check runs every five minutes and the copy is re-read only when Immich changed.

## After setup

1. Select **Add camera** on the Who's There entry, and choose the camera.
2. The triggers (person, visitor, doorbell) and motion sensors are suggested from the camera's own device. Check them and continue.
3. Leave **Response** on **Instant** unless the camera's bandwidth matters. It keeps the stream connected without decoding and Immich's face models loaded, so recognition starts within a tenth of a second. It costs about 2 % of one CPU core.
4. Walk up to the camera, and watch `sensor.<camera>_people_in_view`. Every result's distance and margin is on `event.<camera>_face_recognition`; [docs/tuning.md](docs/tuning.md) explains the thresholds under **Reconfigure** on the camera.

## Entities

Each camera gets its own device:

| Entity | What it shows |
|---|---|
| `sensor.<camera>_people_in_view` | Who is in view right now: names, `Unknown` for a face not in Immich, or `Nobody`. Attributes `people` (list of names) and `unknown` (count) for automations |
| `binary_sensor.<camera>_recognizing_faces` | On while recognising (a person/visitor/doorbell trigger, or a face seen during motion) |
| `event.<camera>_face_recognition` | `recognized` once per name per visit, and `unknown`. Attributes carry the last result's name, distance, margin and latency |
| `image.<camera>_last_face` | A crop of the last face, named or not |
| `switch.<camera>_face_recognition` | Turns recognition off |
| `button.<camera>_recognize_face_now` | Starts recognition by hand, for 10 seconds |

On the camera's device these show the Who's There logo, so they stand apart from the camera's own entities; the switch is under Configuration and the binary sensor under Diagnostic. The face crop keeps its own picture.

The library gets a device named after the Immich user, with `sensor.<library>_known_people` and `button.<library>_re_read_face_library`.

## How it decides

A face is followed across frames and its last 8 frames are averaged. It gets a name when that average is within `max_distance` (0.58) of a person in Immich, at least `min_margin` (0.12) closer than the next person, with at least `min_frames` (2) frames in it. A face whose closest person stays further than `unknown_distance` (0.68) shows as `Unknown`; in between it is left undecided, which is usually someone you know who is turned away.

Recognition looks for faces while motion is on, and runs fast from the first face or the first person/visitor/doorbell trigger until every face in view has a name. It stops 3 seconds after the last trigger turns off and no face is in view.

The defaults are calibrated on real doorbell recordings. How it works, every setting with example values, and how to tune from your own results: [docs/tuning.md](docs/tuning.md).

## Privacy

Everything stays local, and nothing is written to Immich unless you turn on the door album. Home Assistant stores the copy of the face embeddings and one face crop for the model warm-up in `config/.storage/whosthere_*`, and its backups include them. Someone removed or unnamed in Immich leaves the copy at the next check, and faces in Immich's locked folder are never read. Visit frames are kept in memory only.

The door album (optional, off by default) uploads faces the camera could not name to an Immich album, archived, so you can name them there and the library learns the door's own light and angles. That stores visitors' faces in Immich, strangers included: unnamed ones go to Immich's trash after 7 days (configurable). How it works and its safeguards: [docs/door-album.md](docs/door-album.md).

## Documentation

- [Tuning](docs/tuning.md): how a name is decided, every setting with example values, and how they were calibrated
- [Architecture](docs/architecture.md): the parts and how a visit runs through them
- [Latency](docs/latency.md): what each step costs, and the end-to-end replay of real recordings
- [Design](docs/design.md): latency budget and edge cases
- [Door album](docs/door-album.md): the optional album for faces the camera couldn't name

## Help and feedback

### Debug logging

Under **Settings** > **Devices & services** > **Who's There**, open the menu and pick **Enable debug logging**, reproduce the problem, then **Disable debug logging** to download the log. Or in `configuration.yaml`:

```yaml
logger:
  logs:
    custom_components.whosthere: debug
```

### Issues

- **Bugs and feature requests:** [Issues](https://github.com/jkaberg/hass-whosthere/issues). Include a debug log and the integration's **Download diagnostics** (on the entry's ⋮ menu), since it shows what the last visits saw.

Who's There is a spare-time project, and pull requests are the best way to help. The checks run with:

```sh
uv sync
uv run ruff format --check . && uv run ruff check . && uv run pytest
```

If you'd like to support the project, you can [buy me a coffee](https://buymeacoffee.com/jkaberg).
