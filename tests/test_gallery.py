import numpy as np
from whosthere.gallery import DIM, Gallery, PersonEntry, normalize, prune_outliers
from whosthere.immich import parse_embedding
from whosthere.models import FaceRecord

rng = np.random.default_rng(1)


def person_faces(center, n, spread=0.35):
    return normalize(center + spread * rng.standard_normal((n, DIM)) / np.sqrt(DIM))


def make(*people):
    g = Gallery()
    for pid, name, emb in people:
        g.people[pid] = PersonEntry(pid, name, [f"{pid}-{i}" for i in range(len(emb))], emb)
    g.rebuild()
    return g


def test_match_closest_and_margin():
    a, b = normalize(rng.standard_normal(DIM)), normalize(rng.standard_normal(DIM))
    g = make(("1", "Anna", person_faces(a, 10)), ("2", "Bo", person_faces(b, 10)))
    m = g.match(a)
    assert m.name == "Anna" and m.distance < 0.2 and m.margin > 0.5


def test_same_name_twice_counts_as_one_name():
    """Unmerged people with one name must not cancel each other via the margin."""
    a, b = normalize(rng.standard_normal(DIM)), normalize(rng.standard_normal(DIM))
    g = make(("1", "Anna", person_faces(a, 5)), ("3", " anna ", person_faces(a, 5)), ("2", "Bo", person_faces(b, 5)))
    m = g.match(a)
    assert g.person_count == 2 and m.name == "Anna" and m.margin > 0.5


def test_empty_gallery():
    assert Gallery().match(np.ones(DIM)) is None


def test_prune_drops_wrongly_tagged_face():
    a, stranger = normalize(rng.standard_normal(DIM)), normalize(rng.standard_normal(DIM))
    emb = np.vstack([person_faces(a, 12), stranger[None]])
    keep = prune_outliers(emb)
    assert keep[:12].all() and not keep[12]


def test_prune_keeps_minimum():
    emb = normalize(rng.standard_normal((4, DIM)))
    assert prune_outliers(emb).sum() >= 3


def test_save_load_roundtrip(tmp_path):
    a = normalize(rng.standard_normal(DIM))
    g = make(("1", "Anna", person_faces(a, 3)))
    g.synced_at, g.model_id = 123.0, "buffalo_l"
    p = str(tmp_path / "g.npz")
    g.save(p)
    h = Gallery.load(p)
    assert h.synced_at == 123.0 and h.person_count == 1 and h.match(a).name == "Anna"
    assert h.people["1"].face_ids == ["1-0", "1-1", "1-2"] and h.model_id == "buffalo_l" and h.dim == DIM


def test_from_faces_groups_and_prunes():
    a, b, stranger = (normalize(rng.standard_normal(DIM)) for _ in range(3))
    faces = [FaceRecord("1", " Anna  Lee", f"a{i}", e) for i, e in enumerate(person_faces(a, 12))]
    faces += [FaceRecord("1", "Anna Lee", "wrong", stranger)]  # a wrongly tagged face
    faces += [FaceRecord("2", "Bo", f"b{i}", e) for i, e in enumerate(person_faces(b, 5))]
    g, dropped = Gallery.from_faces(faces, "m1")
    assert g.model_id == "m1" and g.person_count == 2 and g.face_count == 17
    assert dropped == {"Anna Lee": 1} and "wrong" not in g.people["1"].face_ids
    assert g.match(a).name == "Anna Lee" and g.match(a).person_id == "1"


def test_from_faces_other_dimension():
    g, _ = Gallery.from_faces([FaceRecord("1", "Anna", "f", np.ones(128, np.float32))], "small")
    assert g.dim == 128 and g.match(np.ones(128)).distance < 1e-6
    assert Gallery.from_faces([], "m")[0].person_count == 0


def test_load_old_version_is_empty(tmp_path):
    import json

    p = tmp_path / "v1.npz"
    with open(p, "wb") as fh:
        np.savez(fh, meta=np.frombuffer(json.dumps({"version": 1, "people": []}).encode(), np.uint8))
    assert Gallery.load(str(p)).person_count == 0


def test_load_missing_or_broken(tmp_path):
    assert Gallery.load(str(tmp_path / "none.npz")).person_count == 0
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"junk")
    assert Gallery.load(str(bad)).person_count == 0


def test_parse_embedding_string_and_list():
    assert parse_embedding("[1, 2.5]").tolist() == [1.0, 2.5]
    assert parse_embedding([1, 2]).dtype == np.float32


# ------------------------------------------------------------------ door faces


def door_gallery():
    a, b = normalize(rng.standard_normal(DIM)), normalize(rng.standard_normal(DIM))
    door = normalize(rng.standard_normal(DIM))  # what every face at the door shares
    g = Gallery()
    anna = np.vstack([person_faces(a, 5), normalize(a + 2 * door)[None]])
    g.people["a"] = PersonEntry("a", "Anna", [f"a{i}" for i in range(6)], anna, np.array([False] * 5 + [True]))
    g.people["b"] = PersonEntry("b", "Bo", [f"b{i}" for i in range(5)], person_faces(b, 5))
    g.rebuild()
    return g, a, b, door


def test_door_face_reports_how_far_the_photos_are():
    g, a, _b, door = door_gallery()
    stranger = normalize(normalize(rng.standard_normal(DIM)) + 2 * door)
    m = g.match(stranger)
    assert m.name == "Anna" and m.door  # the door face pulls the stranger to Anna
    assert m.photo_distance > m.distance + 0.3  # her photos do not agree
    assert m.nearest_photo_distance > 0.7 and m.nearest_by_photo == m.nearest_photo_distance
    anna = g.match(a)
    assert not anna.door and anna.by_photo == anna.distance


def test_without_door_faces_photo_distance_is_the_distance():
    g = make(("a", "Anna", person_faces(normalize(rng.standard_normal(DIM)), 3)))
    m = g.match(g._matrix[0])
    assert m.photo_distance is None and m.by_photo == m.distance == m.nearest_by_photo


def test_name_with_door_faces_only_is_judged_on_them():
    c = normalize(rng.standard_normal(DIM))
    g = Gallery()
    g.people["v"] = PersonEntry("v", "Visitor", ["v1", "v2"], person_faces(c, 2), np.array([True, True]))
    g.rebuild()
    m = g.match(c)
    assert m.name == "Visitor" and m.photo_distance == m.distance


def test_door_faces_are_pruned_apart_from_photos():
    a, ir = normalize(rng.standard_normal(DIM)), normalize(rng.standard_normal(DIM))
    photos = [FaceRecord("a", "Anna", f"p{i}", e) for i, e in enumerate(person_faces(a, 20))]
    night = [FaceRecord("a", "Anna", f"d{i}", e, True) for i, e in enumerate(person_faces(normalize(a + 3 * ir), 3))]
    g, dropped = Gallery.from_faces(photos + night, "m")
    assert not dropped and g.face_count == 23 and g.door_face_count == 3
    pooled = [FaceRecord(f.person_id, f.name, f.face_id, f.embedding) for f in photos + night]
    _g, dropped = Gallery.from_faces(pooled, "m")
    assert dropped == {"Anna": 3}  # pooled with the photos, the night faces would be lost


def test_door_mask_survives_save_and_load(tmp_path):
    g, *_ = door_gallery()
    g.save(str(tmp_path / "g.npz"))
    h = Gallery.load(str(tmp_path / "g.npz"))
    assert h.door_face_count == 1 and h.people["a"].door_mask().tolist() == [False] * 5 + [True]
