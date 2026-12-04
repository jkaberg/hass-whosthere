"""EmbeddingRecognizer with a fake embedder and a fake face library."""

import io

import numpy as np
from PIL import Image
import pytest
from whosthere.decision import Rules
from whosthere.gallery import DIM, normalize
from whosthere.models import BackendError, DetectedFace, FaceRecord
from whosthere.recognition import EmbeddingRecognizer

rng = np.random.default_rng(2)
ANNA, BO, STRANGER = (normalize(rng.standard_normal(DIM)) for _ in range(3))
RULES = Rules(0.5, 0.06, 2)


def jpeg(w=640, h=480) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 90, 90)).save(buf, "JPEG")
    return buf.getvalue()


class FakeEmbedder:
    def __init__(self):
        self.model_id = "buffalo_l"
        self.faces: list[DetectedFace] = []
        self.calls = 0
        self.fail = False

    def set_model(self, model):
        self.model_id = model

    async def detect(self, data, timeout=20):
        self.calls += 1
        if self.fail:
            raise BackendError("ml down")
        return list(self.faces), 640, 480


class FakeLibrary:
    def __init__(self):
        self.rev = "r1"
        self.model_name = "buffalo_l"
        self.records = [FaceRecord("p1", "Anna", f"a{i}", ANNA) for i in range(3)]
        self.records += [FaceRecord("p2", "Bo", f"b{i}", BO) for i in range(3)]
        self.pulls = 0
        self.fail = False

    async def model(self):
        return self.model_name

    async def revision(self):
        if self.fail:
            raise BackendError("db down")
        return self.rev

    async def faces(self):
        self.pulls += 1
        return list(self.records)


async def run_blocking(fn, *args):
    return fn(*args)


@pytest.fixture
def rec(tmp_path):
    changes = []
    r = EmbeddingRecognizer(
        FakeEmbedder(),
        FakeLibrary(),
        run_blocking,
        str(tmp_path / "g.npz"),
        str(tmp_path / "w.jpg"),
        RULES,
        on_change=lambda: changes.append(1),
    )
    r.changes = changes
    return r


async def test_refresh_mirrors_and_skips_when_unchanged(rec):
    (await rec.load())
    assert rec.status == "empty"
    assert (await rec.refresh()) and rec.status == "ready" and rec.gallery.person_count == 2
    assert not (await rec.refresh()) and rec.source.pulls == 1  # same revision: no pull
    rec.source.rev = "r2"
    assert (await rec.refresh()) and rec.source.pulls == 2
    assert (await rec.refresh(force=True)) and rec.source.pulls == 3
    assert rec.changes


async def test_failure_keeps_last_copy_and_restart_uses_disk(rec, tmp_path):
    (await rec.refresh())
    rec.source.fail = True
    assert not (await rec.refresh())
    assert rec.status == "ready" and rec.gallery.person_count == 2 and rec.last_error == "db down"
    again = EmbeddingRecognizer(
        FakeEmbedder(), rec.source, run_blocking, str(tmp_path / "g.npz"), str(tmp_path / "w.jpg"), RULES
    )
    (await again.load())
    assert again.status == "ready" and again.gallery.person_count == 2


async def test_failure_with_nothing_cached_is_an_error(rec):
    rec.source.fail = True
    (await rec.load())
    (await rec.refresh())
    assert rec.status == "error"


async def test_model_follows_the_library(rec):
    rec.source.model_name = "antelopev2"
    (await rec.refresh())
    assert rec.embedder.model_id == "antelopev2" and rec.gallery.model_id == "antelopev2"


async def test_recognize_matches_every_face(rec):
    (await rec.refresh())
    rec.embedder.faces = [DetectedFace((10, 10, 110, 130), 0.9, ANNA), DetectedFace((300, 10, 400, 130), 0.8, STRANGER)]
    obs = await rec.recognize(jpeg())
    assert (obs.width, obs.height) == (640, 480)
    anna, stranger = obs.faces
    assert anna.match.name == "Anna" and anna.match.distance < 0.01 and anna.score == 0.9
    assert stranger.match.distance > 0.5


async def test_warm_crop_only_from_a_known_face(rec, tmp_path):
    (await rec.refresh())
    rec.embedder.faces = [DetectedFace((10, 10, 110, 130), 0.9, STRANGER)]
    await rec.recognize(jpeg())
    assert not (tmp_path / "w.jpg").exists()
    (await rec.warmup())
    assert rec.embedder.calls == 1  # nothing to warm up with yet
    rec.embedder.faces = [DetectedFace((10, 10, 110, 130), 0.9, ANNA)]
    await rec.recognize(jpeg())
    assert (tmp_path / "w.jpg").exists()
    (await rec.warmup())
    (await rec.warmup())  # rate limited
    assert rec.embedder.calls == 3


async def test_recognize_error_propagates(rec):
    rec.embedder.fail = True
    with pytest.raises(BackendError):
        await rec.recognize(jpeg())


async def test_unwritable_copy_still_recognizes(rec, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    rec._gallery_path = str(blocker / "g.npz")
    assert (await rec.refresh()) and rec.status == "ready" and rec.gallery.person_count == 2
