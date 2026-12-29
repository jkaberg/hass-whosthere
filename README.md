![Who's There](https://raw.githubusercontent.com/jkaberg/hass-whosthere/main/docs/images/brand/logo.png#gh-light-mode-only)
![Who's There](https://raw.githubusercontent.com/jkaberg/hass-whosthere/main/docs/images/brand/dark_logo.png#gh-dark-mode-only)

[![Home Assistant Marketplace](https://img.shields.io/badge/Home%20Assistant-Marketplace-18BCF2.svg)](https://www.home-assistant.io/integrations/marketplace/)
[![Home Assistant 2026.1 or newer](https://img.shields.io/badge/Home%20Assistant-2026.1%2B-18BCF2.svg)](https://www.home-assistant.io/)
[![Immich 3.x](https://img.shields.io/badge/Immich-3.x-4250AF.svg)](https://immich.app)
[![Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/jkaberg)

Who's There tells Home Assistant who is in front of a camera. It recognises the people you have named in [Immich](https://immich.app), and shows `Unknown` for anyone else.

## What it does

- Recognises the people you have named in Immich.
- Names a face about one second after it is visible.
- Works with any camera Home Assistant can stream. Motion, person detection or a doorbell press triggers detection it.
- Adds a sensor with the people in the picture, events, a picture of the last face and a button to start recognition by hand.
- Runs locally.
- Can upload faces it could not name to an Immich album, so you can name them and improve recognition.

## Requirements

- Home Assistant 2026.1 or newer.
- Immich 3.x. Home Assistant must reach Immich's database (Postgres, port 5432) and machine learning (port 3003). On Docker, put Home Assistant on Immich's network. The database host is then `database`.
- A database user that can read Immich's tables. Immich's own user works. A read-only user is safer:

  ```sql
  CREATE ROLE whosthere LOGIN PASSWORD '...';
  GRANT SELECT ON person, person_group, asset_face, face_search, asset,
    "user", system_metadata, asset_metadata, asset_face_audit, person_audit TO whosthere;
  ```

- A camera with an RTSP stream.
- A sensor or event that turns on when someone is there. For example `Person` or `Visitor` on Reolink, or `Person detected` or the doorbell event on UniFi Protect.

Recommended settings on Immich machine learning:

- `MACHINE_LEARNING_MODEL_TTL=0` keeps the face models loaded. Without it, the first face after an idle hour takes one extra second.
- `MACHINE_LEARNING_PRELOAD__FACIAL_RECOGNITION__DETECTION=buffalo_l` and `MACHINE_LEARNING_PRELOAD__FACIAL_RECOGNITION__RECOGNITION=buffalo_l` load the models when Immich starts.
- Optional: a GPU. On an Intel iGPU, the `release-openvino` image cuts the time per frame from 157 to 91 ms (UHD 630). Then set the camera to 10 frames a second.

> [!NOTE]
> Who's There reads Immich's database because Immich's API can't search faces. An Immich update that changes the database can therefore break Who's There. [immich-app/immich#33849](https://github.com/immich-app/immich/pull/33849) added face search to the API, but it was closed because of the Immich team's outdated view on LLM-assisted contributions. I won't open a new PR. If someone else wants to, go ahead and let me know, so Who's There can switch to an API key instead of the database.

## Installation

### Marketplace

[![Open your Home Assistant instance and open Who's There in the Marketplace.](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=jkaberg&repository=hass-whosthere&category=integration)

1. Select the button above. Or go to **Settings** > **Marketplace** and search for **Who's There**.
2. If the Marketplace doesn't list it yet, select **Add from link** and enter `https://github.com/jkaberg/hass-whosthere`.
3. Select **Install**.
4. Restart Home Assistant if a repair asks for it.

The [Marketplace](https://www.home-assistant.io/integrations/marketplace/) is built into Home Assistant 2026.11 and newer. On an older version, use its predecessor [HACS](https://my.home-assistant.io/redirect/hacs_repository/?owner=jkaberg&repository=hass-whosthere&category=integration).

### Manual

1. Download the source code (zip) from the latest [release](https://github.com/jkaberg/hass-whosthere/releases) and unpack it.
2. Copy `custom_components/whosthere/` into the `custom_components/` folder of your Home Assistant configuration. Create the folder if it's missing.
3. Restart Home Assistant.

Manual installs don't update. Repeat these steps for each release.

## Setup

[![Open your Home Assistant instance and start setting up Who's There.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=whosthere)

1. Select the button above. Or go to **Settings** > **Devices & services**, select **Add integration**, and search for **Who's There**.
2. Enter the Immich machine learning URL and the database connection.
3. Pick the Immich user whose people to recognise. You only get this step if more than one user has named people.

Who's There copies the newest 40 usable faces of each named person. This takes a second or two. Every five minutes it checks Immich, and copies again only if something changed.

## Add a camera

1. Select **Add camera** on the Who's There entry, and choose the camera.
2. Check the suggested triggers (person, visitor, doorbell) and motion sensors. They come from the camera's device.
3. Keep **Response** on **Instant**. Recognition then starts within a tenth of a second, for about 2 % of one CPU core. Pick another option only to save camera bandwidth.
4. Walk up to the camera and watch `sensor.<camera>_people_in_view`. `event.<camera>_face_recognition` shows the distance and margin of each result. Change the thresholds under **Reconfigure** on the camera. [docs/tuning.md](docs/tuning.md) explains them.

A camera with two-way audio, such as a Reolink doorbell, also offers **Speaker for messages**. It adds a media player for greetings and other messages on the camera's speaker, and needs a go2rtc server. See [docs/speaker.md](docs/speaker.md).

## Entities

Each camera gets its own device:

| Entity | What it shows |
|---|---|
| `sensor.<camera>_people_in_view` | Who is in view: names, `Unknown` for a face not in Immich, or `Nobody`. Attributes `people` (list of names) and `unknown` (count) for automations |
| `binary_sensor.<camera>_recognizing_faces` | On while recognising: after a person, visitor or doorbell trigger, or a face seen during motion |
| `event.<camera>_face_recognition` | `recognized` once per name per visit, or `unknown`. Attributes: name, distance, margin and latency of the last result |
| `image.<camera>_last_face` | A picture of the last face, named or not |
| `switch.<camera>_face_recognition` | Turns recognition off |
| `button.<camera>_recognize_face_now` | Starts recognition for 10 seconds |
| `media_player.<camera>_speaker` | Optional. Plays text-to-speech and recordings on the camera's speaker, eg a greeting when a known face unlocks the door. See [docs/speaker.md](docs/speaker.md) |

These entities use the Who's There logo as their icon, so you can tell them from the camera's own. The face picture shows the face. The switch is under Configuration, the binary sensor under Diagnostic.

The library gets a device named after the Immich user, with `sensor.<library>_known_people` and `button.<library>_re_read_face_library`.

## How it decides

Who's There follows each face across frames and averages its last 8 frames. Distance measures how far that average is from a person in Immich. Lower is a closer match.

A face gets a name when all three are true:

- Distance to the person is at most `max_distance` (0.58).
- The next closest person is at least `min_margin` (0.12) further away.
- The average has at least `min_frames` (2) frames.

A face is `Unknown` when even the closest person is further than `unknown_distance` (0.68). Between 0.58 and 0.68 the face stays undecided. That is usually someone you know who is facing away.

Who's There doesn't look for faces until something moves. During motion it checks twice a second. From the first face, or a person or doorbell trigger, it runs at 5 frames a second (10 with Immich machine learning on a GPU) until every face in view has a name. It stops 3 seconds after the last trigger turns off and no face is in view.

[docs/tuning.md](docs/tuning.md) covers every setting with example values, and how to tune from your own results.

## Privacy

Everything stays local. Who's There writes nothing to Immich unless you turn on the door album.

- The face data copy, and one face picture for warming up the model, are stored in `config/.storage/whosthere_*`. Home Assistant backups include them.
- People you remove or unname in Immich are dropped at the next check.
- Faces in Immich's locked folder are never read.
- Camera frames stay in memory and are never saved.

The door album is optional and off by default. It uploads faces the camera couldn't name to an archived Immich album. Name them there, and recognition improves for that camera's light and angle. This stores visitors' faces in Immich, strangers included. Faces nobody names go to Immich's trash after 7 days. You can change the number of days. See [docs/door-album.md](docs/door-album.md) for details and safeguards.

## Documentation

- [Checklist](docs/checklist.md): camera, Home Assistant and Immich settings to check for good recognition
- [Tuning](docs/tuning.md): how a name is decided, every setting with example values, and how they were calibrated
- [Architecture](docs/architecture.md): the parts and how a visit runs through them
- [Latency](docs/latency.md): what each step costs, and the end-to-end replay of real recordings
- [Design](docs/design.md): latency budget and edge cases
- [Door album](docs/door-album.md): the optional album for faces the camera couldn't name
- [Speaker](docs/speaker.md): the optional media player on a doorbell's speaker, and a greeting for whoever the door opens for

## Help and feedback

### Debug logging

1. Go to **Settings** > **Devices & services** > **Who's There**, open the menu and select **Enable debug logging**.
2. Reproduce the problem.
3. Select **Disable debug logging**. The log downloads.

Or add this to `configuration.yaml`:

```yaml
logger:
  logs:
    custom_components.whosthere: debug
```

### Issues

Report bugs and feature requests under [Issues](https://github.com/jkaberg/hass-whosthere/issues). Include a debug log and the diagnostics (**Download diagnostics** in the entry's ⋮ menu). The diagnostics show what happened during the last visits. Names are replaced with `person_1`, `person_2` and so on, and logins are left out. A debug log does contain names, so check it before you post it.

Who's There is a spare-time project. Pull requests are the best way to help. Run the checks with:

```sh
uv sync
uv run ruff format --check . && uv run ruff check . && uv run pytest
```

If you'd like to support the project, you can [buy me a coffee](https://buymeacoffee.com/jkaberg).
