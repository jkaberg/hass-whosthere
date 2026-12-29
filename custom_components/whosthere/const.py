"""Constants for Who's There."""

from __future__ import annotations

DOMAIN = "whosthere"

# backend entry (face library and face model)
CONF_BACKEND = "backend"
BACKEND_IMMICH = "immich"
CONF_ML_URL = "ml_url"
CONF_DB_HOST = "db_host"
CONF_DB_PORT = "db_port"
CONF_DB_USER = "db_user"
CONF_DB_PASSWORD = "db_password"
CONF_DB_NAME = "db_name"
CONF_OWNER = "owner"

# door album (optional, on the backend entry)
CONF_DOOR = "door_album"
CONF_API_URL = "api_url"
CONF_API_KEY = "api_key"
CONF_ALBUM = "album"
CONF_ARCHIVE = "archive"
CONF_DOOR_KINDS = "door_kinds"
CONF_DOOR_IMAGE = "door_image"
CONF_KEEP_DAYS = "keep_days"
CONF_PER_HOUR = "per_hour"
CONF_DOOR_FACES = "door_faces"
DOOR_DEFAULTS = {
    CONF_API_URL: "http://immich-server:2283",
    CONF_ALBUM: "Who is there?",
    CONF_ARCHIVE: True,
    CONF_DOOR_KINDS: "all",
    CONF_DOOR_IMAGE: "frame",
    CONF_KEEP_DAYS: 7,
    CONF_PER_HOUR: 20,
    # door faces per person in the library, on top of FACES_PER_PERSON photos
    CONF_DOOR_FACES: 10,
}
DOOR_EXPIRE_HOURS = 24

# camera subentry
SUBENTRY_CAMERA = "camera"
CONF_CAMERA = "camera"
CONF_TRIGGERS = "triggers"
CONF_WARMUP = "warmup"
CONF_STREAM_MODE = "stream_mode"
CONF_MAX_DISTANCE = "max_distance"
CONF_MIN_MARGIN = "min_margin"
CONF_MIN_FRAMES = "min_frames"
CONF_SESSION_TIMEOUT = "session_timeout"
CONF_FPS = "fps"
CONF_MIN_FACE_PX = "min_face_px"
CONF_MIN_FACE_SCORE = "min_face_score"
CONF_UNKNOWN_DISTANCE = "unknown_distance"
CONF_DOOR_UPLOAD = "door_upload"  # send this camera's unnamed faces to the door album
CONF_SPEAKER = "speaker"  # media player on the camera's speaker (two-way audio)
CONF_GO2RTC_URL = "go2rtc_url"  # the go2rtc server the speaker plays through
CONF_GO2RTC_USER = "go2rtc_username"
CONF_GO2RTC_PASSWORD = "go2rtc_password"

STREAM_ALWAYS = "always"
STREAM_MOTION = "motion"
STREAM_TRIGGER = "trigger"
STREAM_MODES = [STREAM_ALWAYS, STREAM_MOTION, STREAM_TRIGGER]

# Per camera. Distance and margin defaults come from the backend's model
# (Recognizer.default_rules), since distances differ between models.
DEFAULTS = {
    CONF_STREAM_MODE: STREAM_ALWAYS,
    # Frames of a face averaged before its name is published.
    CONF_MIN_FRAMES: 2,
    # How long a doorbell ring (no off state) keeps recognition going.
    CONF_SESSION_TIMEOUT: 10,
    # Frames per second while a face has no name yet. 5 named as many faces as
    # fast as 10 with 27 % fewer ML calls (two requests on one CPU slow each
    # other down); 3 was slower (tools/sim.py, docs/latency.md).
    CONF_FPS: 5.0,
    CONF_MIN_FACE_PX: 48,
    CONF_MIN_FACE_SCORE: 0.7,
    CONF_DOOR_UPLOAD: True,
    CONF_SPEAKER: False,
}

# face library
FACES_PER_PERSON = 40
REFRESH_MINUTES = 5  # change check against the library (a few ms when nothing changed)

# runtime
STREAM_LINGER_S = 60  # keep the stream after the last motion/trigger (motion mode)
MAX_FRAME_WIDTH = 1920
HISTORY = 20

EVENT_RECOGNIZED = "recognized"
EVENT_UNKNOWN = "unknown"

#: The logo, shown as the picture of the entities that sit on a camera's own
#: device so they read as ours among its rows. HA's `/api/brands/` needs a
#: signed token an entity picture cannot carry. The static route is served with
#: a month-long cache, so `v` changes whenever icon.png does.
BRAND_ICON_PATH = f"/{DOMAIN}_static/icon.png"
BRAND_ICON_URL = f"{BRAND_ICON_PATH}?v=2"

SIGNAL_UPDATE = f"{DOMAIN}_update_{{}}"
SIGNAL_GALLERY = f"{DOMAIN}_gallery_{{}}"
