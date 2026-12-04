"""Door album: what is sent, limits, the album, retries and expiry (no Home Assistant)."""

import asyncio
from datetime import datetime
import io

from PIL import Image
import pytest
from whosthere import door as door_mod
from whosthere.door import KIND_UNDECIDED, KIND_UNKNOWN, DoorAlbum, DoorFace, DoorSettings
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


def face(kind=KIND_UNKNOWN, camera="Door"):
    return DoorFace(camera, kind, 0.7, jpeg(), (200, 150, 260, 230), 640, 480, datetime(2026, 12, 4, 18, 30))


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
    assert meta == {"whosthere": {"entry": "e1", "camera": "Door", "kind": "unknown", "distance": 0.7}}
    assert api.added == [("album-Who is there?-0", ["asset1"])] and a.uploaded == 1


async def test_whole_frame_and_existing_album():
    api = FakeAPI()
    api.albums["Porch"] = "a9"
    a, _ = album(api, album="Porch", archive=False)  # the whole frame is the default
    a.submit(face())
    await drain(a)
    assert Image.open(io.BytesIO(api.uploads[0][0])).size == (640, 480)
    assert api.uploads[0][2] is False and api.added == [("a9", ["asset1"])]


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
