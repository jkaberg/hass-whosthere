"""Door album: what is sent, limits, the album, retries and expiry (no Home Assistant)."""

import asyncio
from datetime import datetime
import io

from PIL import Image
import pytest
from whosthere import door as door_mod
from whosthere.door import KIND_UNDECIDED, KIND_UNKNOWN, DoorAlbum, DoorFace, DoorSettings, Shot, sharpest
from whosthere.immich import ImmichAuthError, ImmichError
from whosthere.immich_api import ImmichNotFound


class FakeAPI:
    def __init__(self):
        self.uploads, self.added, self.deleted, self.albums = [], [], [], {}
        self.fail: list[Exception] = []
        self.album_fail: list[Exception] = []

    async def upload(self, jpeg, filename, taken, archive, metadata):
        if self.fail:
            raise self.fail.pop(0)
        self.uploads.append((jpeg, filename, archive, metadata))
        return f"asset{len(self.uploads)}"

    async def find_album(self, name):
        return self.albums.get(name)

    async def create_album(self, name):
        self.albums[name] = f"album-{name}-{len(self.albums)}"
        return self.albums[name]

    async def add_to_album(self, album, ids):
        if self.album_fail:
            raise self.album_fail.pop(0)
        self.added.append((album, ids))

    async def delete(self, ids, force=False):
        self.deleted.append(ids)


class FakeDB:
    def __init__(self, ids=()):
        self.ids = list(ids)
        self.asked = []

    async def expired_door_photos(self, entry, days):
        self.asked.append((entry, days))
        return self.ids


async def run(fn, *args):
    return fn(*args)


def jpeg(w=640, h=480):
    buf = io.BytesIO()
    Image.new("RGB", (w, h)).save(buf, "JPEG")
    return buf.getvalue()


AT = datetime(2026, 12, 4, 18, 30)
BOX = (200, 150, 260, 230)


def shot(data=None, quality=50.0, at=AT):
    return Shot(data or jpeg(), BOX, 640, 480, quality, at)


def face(kind=KIND_UNKNOWN, camera="Door"):
    return DoorFace(camera, kind, 0.7, [shot()])


def textured(blur: float = 0.0) -> bytes:
    """A frame whose face region is detailed, optionally blurred."""
    import numpy as np
    from PIL import ImageFilter

    rng = np.random.default_rng(3)
    im = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def album(api=None, db=None, clock=lambda: 0.0, **settings):
    errors = []
    a = DoorAlbum(api or FakeAPI(), db or FakeDB(), "e1", DoorSettings(**settings), run, errors.append, clock)
    return a, errors


async def drain(a: DoorAlbum):
    a.start(asyncio.ensure_future)
    await asyncio.wait_for(a._queue.join(), 2)
    a.stop()


async def test_uploads_a_crop_archived_and_tagged_into_the_album():
    api = FakeAPI()
    a, _ = album(api, image="crop")
    assert a.submit(face())
    await drain(a)
    data, filename, archive, meta = api.uploads[0]
    im = Image.open(io.BytesIO(data))
    assert (im.width, im.height) == (180, 240)  # three face widths, not the frame
    assert archive and filename == "whosthere-20261204-183000-unknown.jpg"
    door = meta["whosthere"]
    assert {k: door[k] for k in ("entry", "camera", "kind", "distance")} == {
        "entry": "e1",
        "camera": "Door",
        "kind": "unknown",
        "distance": 0.7,
    }
    assert door["face_px"] == 60 and 0 < door["off_centre"] < 1 and door["sharpness"] >= 0
    assert api.added == [("album-Who is there?-0", ["asset1"])] and a.uploaded == 1


async def test_whole_frame_and_existing_album():
    api = FakeAPI()
    api.albums["Porch"] = "a9"
    a, _ = album(api, album="Porch", archive=False)  # the whole frame is the default
    a.submit(face())
    await drain(a)
    assert Image.open(io.BytesIO(api.uploads[0][0])).size == (640, 480)
    assert api.uploads[0][2] is False and api.added == [("a9", ["asset1"])]


def test_the_sharpest_good_shot_is_sent():
    blurred = shot(textured(blur=4), quality=100)  # biggest and most confident, but blurred
    sharp = shot(textured(), quality=60)  # good enough, and sharp
    tiny = shot(textured(), quality=20)  # sharp, but far smaller: not a candidate
    assert sharpest([blurred, sharp, tiny]).shot is sharp
    assert sharpest([blurred, tiny]).shot is blurred


def test_an_equally_sharp_face_nearer_the_centre_wins():
    data = textured()
    edge = Shot(data, (0, 0, 60, 80), 640, 480, 50.0, AT)  # top-left corner
    centre = Shot(data, (290, 200, 350, 280), 640, 480, 50.0, AT)
    pick = sharpest([edge, centre])
    assert pick.shot is centre and pick.off_centre < 0.1 and pick.sharpness > 0


def test_a_face_keeps_its_best_shots():
    from whosthere.door import SHOTS_PER_FACE

    f = DoorFace("Door", "", None, [])
    for q in range(SHOTS_PER_FACE + 5):
        f.add(shot(quality=float(q)))
    assert len(f.shots) == SHOTS_PER_FACE and min(s.quality for s in f.shots) == 5 and f.quality == SHOTS_PER_FACE + 4


async def test_album_deleted_in_immich_is_found_again():
    api = FakeAPI()
    a, _ = album(api)
    a._album_id = "gone"
    api.album_fail = [ImmichNotFound("404")]
    a.submit(face())
    await drain(a)
    assert api.added == [("album-Who is there?-0", ["asset1"])]


async def test_unexpected_error_drops_one_face_and_keeps_going():
    api = FakeAPI()
    a, _ = album(api)
    api.fail = [KeyError("ownerId")]
    a.submit(face())
    a.submit(face())
    await drain(a)  # would hang if the worker had died
    assert a.dropped == 1 and a.uploaded == 1


async def test_undecided_only_skips_unknown_faces():
    a, _ = album(kinds="undecided")
    assert not a.submit(face(KIND_UNKNOWN)) and a.submit(face(KIND_UNDECIDED))


async def test_hourly_limit_per_camera():
    now = [0.0]
    a, _ = album(clock=lambda: now[0], per_hour=2)
    assert a.submit(face()) and a.submit(face()) and not a.submit(face())
    assert a.submit(face(camera="Garage"))
    now[0] = 3601
    assert a.submit(face())
    assert a.limited == 1


async def test_failed_upload_is_retried_then_dropped(monkeypatch):
    monkeypatch.setattr(door_mod, "RETRY_DELAYS_S", (0, 0))
    api = FakeAPI()
    a, _ = album(api)
    api.fail = [ImmichError("down")]
    a.submit(face())
    await drain(a)
    assert a.uploaded == 1 and not a.dropped
    api.fail = [ImmichError("down")] * 3
    a.submit(face())
    await drain(a)
    assert a.dropped == 1 and a.last_error


async def test_refused_key_pauses_and_reports():
    api = FakeAPI()
    a, errors = album(api)
    api.fail = [ImmichAuthError("403")]
    a.submit(face())
    await drain(a)
    assert errors == ["403"] and not a.submit(face()) and a.diagnostics()["paused"]


@pytest.mark.parametrize(("days", "ids", "deleted"), [(7, ["x", "y"], [["x", "y"]]), (7, [], []), (0, ["x"], [])])
async def test_expiry_moves_unnamed_photos_to_the_trash(days, ids, deleted):
    api, db = FakeAPI(), FakeDB(ids)
    a, _ = album(api, db, keep_days=days)
    assert await a.expire() == len(deleted and deleted[0])
    assert api.deleted == deleted
    assert db.asked == ([("e1", days)] if days else [])


@pytest.mark.parametrize("refused", ["database", "key"])
async def test_expiry_blames_the_login_that_was_refused(refused):
    api, db = FakeAPI(), FakeDB(["x"])

    async def refuse(*_):
        raise ImmichAuthError(refused)

    if refused == "database":
        db.expired_door_photos = refuse
    else:
        api.delete = refuse
    a, errors = album(api, db)
    assert await a.expire() == 0
    assert a.last_error == refused
    # only a refused API key pauses the album and raises its repair
    assert errors == (["key"] if refused == "key" else [])
    assert a.diagnostics()["paused"] == (refused == "key")
