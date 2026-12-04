from whosthere.decision import Rules, Session
from whosthere.gallery import Match

R = Rules(max_distance=0.5, min_margin=0.06, min_frames=2)
L = (100, 100, 200, 220)  # left face
RT = (600, 100, 700, 220)  # right face


def m(name, d=0.3, margin=0.2):
    return Match(name.lower(), name, d, margin)


def test_two_agreeing_frames_decide_once():
    s = Session(R)
    assert s.add_frame([(L, m("Anna"))]) == []
    got = s.add_frame([(L, m("Anna", 0.25))])
    assert [x.name for x in got] == ["Anna"] and got[0].distance == 0.25
    assert s.add_frame([(L, m("Anna"))]) == []  # once per visit


def test_two_faces_in_one_frame_do_not_count_twice():
    s = Session(R)
    assert s.add_frame([(L, m("Anna", 0.3)), (RT, m("Anna", 0.45))]) == []


def test_two_people_each_decided():
    s = Session(R)
    s.add_frame([(L, m("Anna")), (RT, m("Bo"))])
    got = s.add_frame([(L, m("Anna")), (RT, m("Bo"))])
    assert sorted(x.name for x in got) == ["Anna", "Bo"]


def test_flipping_face_is_not_decided():
    s = Session(R)
    for name in ["Anna", "Bo", "Anna", "Bo"]:
        assert s.add_frame([(L, m(name))]) == []
    got = s.add_frame([(L, m("Anna"))]) + s.add_frame([(L, m("Anna"))]) + s.add_frame([(L, m("Anna"))])
    assert [x.name for x in got] == ["Anna"]  # 5 Anna vs 2 Bo


def test_far_or_ambiguous_matches_are_unknown():
    s = Session(R)
    s.add_frame([(L, m("Anna", d=0.62))])
    s.add_frame([(L, m("Anna", d=0.3, margin=0.01))])
    s.add_frame([(L, None)])
    assert not s.published and s.unknown_faces == 1


def test_moving_face_keeps_its_track():
    s = Session(R)
    s.add_frame([(L, m("Anna"))])
    got = s.add_frame([((140, 110, 240, 230), m("Anna"))])
    assert [x.name for x in got] == ["Anna"] and len(s.tracks) == 1


def test_settled_after_everyone_decided():
    s = Session(R)
    s.add_frame([(L, m("Anna")), (RT, None)])
    s.add_frame([(L, m("Anna")), (RT, None)])
    assert not s.settled()  # the right face is still undecided
    for _ in range(3):
        s.add_frame([(L, m("Anna"))])
    assert s.settled()


def test_boxes_normalised_across_frame_sizes():
    s = Session(R)
    s.add_frame([((200, 200, 400, 440), m("Anna"))], 2560, 1920)
    got = s.add_frame([((150, 150, 300, 330), m("Anna"))], 1920, 1440)
    assert [x.name for x in got] == ["Anna"] and len(s.tracks) == 1


F = Rules(max_distance=0.5, min_margin=0.06, min_frames=2, fast_distance=0.35, fast_margin=0.15)


def test_fast_path_decides_strong_match_on_first_frame():
    s = Session(F)
    got = s.add_frame([(L, m("Anna", d=0.3, margin=0.2))])
    assert [x.name for x in got] == ["Anna"]


def test_fast_path_needs_distance_and_margin():
    s = Session(F)
    assert s.add_frame([(L, m("Anna", d=0.4, margin=0.2))]) == []
    s2 = Session(F)
    assert s2.add_frame([(L, m("Anna", d=0.3, margin=0.1))]) == []


def test_fast_path_not_after_conflicting_votes():
    s = Session(F)
    s.add_frame([(L, m("Bo", d=0.45))])
    assert s.add_frame([(L, m("Anna", d=0.3, margin=0.2))]) == []


def test_presence_follows_last_seen_and_returns_without_new_result():
    s = Session(R)
    s.add_frame([(L, m("Anna"))], at=0.0)
    s.add_frame([(L, m("Anna"))], at=0.2)
    assert s.present(1.0, hold=3.0) == ["Anna"]
    assert s.present(4.0, hold=3.0) == []
    # back later on the other side of the frame: a new track
    s.add_frame([(RT, m("Anna"))], at=10.0)
    assert s.add_frame([(RT, m("Anna"))], at=10.2) == []  # no second result
    assert s.present(10.5, hold=3.0) == ["Anna"]


def test_undecided_in_view():
    s = Session(R)
    s.add_frame([(L, m("Anna"))], at=0.0)
    assert s.undecided_in_view(0.1, 1.0)
    s.add_frame([(L, m("Anna"))], at=0.2)
    assert not s.undecided_in_view(0.3, 1.0)


def _matcher(gallery: dict):
    """Closest name by cosine distance over a tiny gallery {name: vector}."""
    import numpy as np

    def match(v):
        v = v / np.linalg.norm(v)
        d = sorted((1 - float(v @ (g / np.linalg.norm(g))), n) for n, g in gallery.items())
        return Match(d[0][1].lower(), d[0][1], d[0][0], d[1][0] - d[0][0])

    return match


def test_track_mean_decides_on_the_average():
    import numpy as np

    a, b = np.zeros(8, np.float32), np.zeros(8, np.float32)
    a[0], b[1] = 1, 1
    rules = Rules(max_distance=0.3, min_margin=0.1, min_frames=2, track_mean=True)
    s = Session(rules, matcher=_matcher({"Anna": a, "Bo": b}))
    # each frame alone is too far (distance 0.45), the mean is Anna exactly
    n1 = a + np.array([0, 0, 1.5, 0, 0, 0, 0, 0], np.float32)
    n2 = a + np.array([0, 0, -1.5, 0, 0, 0, 0, 0], np.float32)
    assert s.add_frame([(L, None, n1)]) == []
    got = s.add_frame([(L, None, n2)])
    assert [x.name for x in got] == ["Anna"]


def test_track_mean_falls_back_to_votes_without_embeddings():
    rules = Rules(max_distance=0.5, min_margin=0.06, min_frames=2, track_mean=True)
    s = Session(rules, matcher=lambda v: None)
    s.add_frame([(L, m("Anna"))])
    assert [x.name for x in s.add_frame([(L, m("Anna"))])] == ["Anna"]


def test_track_window_forgets_old_frames():
    import numpy as np

    a, b = np.zeros(8, np.float32), np.zeros(8, np.float32)
    a[0], b[1] = 1, 1
    rules = Rules(max_distance=0.2, min_margin=0.1, min_frames=2, track_mean=True, track_window=3)
    s = Session(rules, matcher=_matcher({"Anna": a, "Bo": b}))
    # three frames far from anyone (turned away), then three clear ones
    turned = np.array([0, 0, 1, 0, 0, 0, 0, 0], np.float32)
    for _ in range(3):
        assert s.add_frame([(L, None, turned)]) == []
    got = []
    for _ in range(3):
        got += s.add_frame([(L, None, a)])
    # with a full running mean the turned frames would keep Anna above 0.2
    assert [x.name for x in got] == ["Anna"]


def test_unknown_only_when_clearly_nobody():
    import numpy as np

    a, b = np.zeros(8, np.float32), np.zeros(8, np.float32)
    a[0], b[1] = 1, 1
    rules = Rules(max_distance=0.2, min_margin=0.1, min_frames=2, track_mean=True, unknown_distance=0.7)
    near = a + np.array([0, 0, 1.2, 0, 0, 0, 0, 0], np.float32)  # Anna at ~0.36: undecided
    far = np.array([0, 0, 1, 0, 0, 0, 0, 0], np.float32)  # 1.0 from both: unknown
    for v, unknown in ((near, 0), (far, 1)):
        s = Session(rules, matcher=_matcher({"Anna": a, "Bo": b}))
        for i in range(6):
            s.add_frame([(L, None, v)], at=i * 0.1)
        assert s.unknown_in_view(0.6, 1.0) == unknown and s.unknown_faces == unknown


def test_two_people_side_by_side_never_share_a_track():
    # only one of the two faces is detected in most frames (turned, blurred):
    # each must stay on its own track, or their embeddings get averaged together
    left, right = (200, 400, 270, 480), (580, 400, 780, 620)  # x 0.11 and 0.31 of 1920
    s = Session(R)
    for i, box in enumerate([left, right, left, right, right, left]):
        s.add_frame([(box, m("Anna" if box == left else "Bo"))], 1920, 1440, at=i * 0.1)
    assert len(s.tracks) == 2
    assert {t.decided for t in s.tracks} == {"Anna", "Bo"}


def test_face_after_a_long_gap_starts_a_new_track():
    s = Session(R)
    s.add_frame([(L, m("Anna"))], at=0.0)
    s.add_frame([(L, m("Anna"))], at=5.0)
    assert len(s.tracks) == 2


# ------------------------------------------------------------------ door faces

RD = Rules(max_distance=0.5, min_margin=0.06, min_frames=2, unknown_distance=0.68)


def test_door_face_alone_does_not_name():
    s = Session(RD)
    near_door = Match("anna", "Anna", 0.45, 0.2, photo_distance=0.75, nearest_photo_distance=0.75, door=True)
    s.add_frame([(L, near_door)])
    s.add_frame([(L, near_door)])
    assert not s.published
    assert s.unknown_faces == 1  # judged on the ordinary photos: nobody


def test_door_face_names_when_the_photos_agree():
    s = Session(RD)
    near = Match("anna", "Anna", 0.45, 0.2, photo_distance=0.6, nearest_photo_distance=0.6, door=True)
    s.add_frame([(L, near)])
    assert [x.name for x in s.add_frame([(L, near)])] == ["Anna"]


def test_face_that_came_close_is_not_unknown_when_it_turns_away():
    import numpy as np

    a, b = np.zeros(8, np.float32), np.zeros(8, np.float32)
    a[0], b[1] = 1, 1
    rules = Rules(max_distance=0.2, min_margin=0.1, min_frames=2, track_mean=True, track_window=2, unknown_distance=0.7)
    s = Session(rules, matcher=_matcher({"Anna": a, "Bo": b}))
    near = a + np.array([0, 0, 1.2, 0, 0, 0, 0, 0], np.float32)  # Anna at ~0.36: undecided, clearly someone
    away = np.array([0, 0, 1, 0, 0, 0, 0, 0], np.float32)  # back of the head on the way out
    for i, v in enumerate([near, near, near, away, away, away]):
        s.add_frame([(L, None, v)], at=i * 0.1)
    assert s.unknown_faces == 0 and s.unknown_in_view(0.6, 1.0) == 0
