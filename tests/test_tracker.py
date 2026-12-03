import numpy as np

from findmystuff.core.tracker import MultiObjectTracker, TrackerConfig
from findmystuff.core.types import Detection


def det(x, y, cls="cup", conf=0.9, feat=None, w=30, h=30):
    return Detection(box=[x, y, x + w, y + h], class_name=cls, confidence=conf, feature=feat)


def test_track_confirmation_after_n_init():
    trk = MultiObjectTracker(TrackerConfig(n_init=3))
    for i in range(2):
        trk.update([det(100 + i, 100)])
        assert not trk.tracks[0].confirmed
    trk.update([det(102, 100)])
    assert trk.tracks[0].confirmed and len(trk.tracks) == 1


def test_single_frame_false_positive_never_confirmed():
    trk = MultiObjectTracker()
    trk.update([det(100, 100), det(400, 300, "remote")])
    for _ in range(5):
        trk.update([det(100, 100)])
    assert [t.class_name for t in trk.tracks] == ["cup"]


def test_identities_kept_for_two_moving_objects():
    trk = MultiObjectTracker(TrackerConfig(n_init=1))
    fa, fb = np.eye(1, 8, 0).ravel(), np.eye(1, 8, 3).ravel()
    for k in range(30):
        trk.update([det(50 + 5 * k, 100, feat=fa), det(300 - 5 * k, 108, feat=fb)], dt=0.1)
    ids = {round(float(t.feature @ fa)): t.track_id for t in trk.tracks}
    assert len(trk.tracks) == 2
    # Objects crossed paths around k = 25; appearance keeps them apart.
    a = next(t for t in trk.tracks if t.feature @ fa > 0.9)
    assert a.box[0] > 150 and ids


def test_class_mismatch_forbidden():
    trk = MultiObjectTracker(TrackerConfig(n_init=1))
    trk.update([det(100, 100, "cup")])
    trk.update([det(100, 100, "book")])
    assert len(trk.tracks) == 2


def test_track_survives_short_occlusion_then_expires():
    trk = MultiObjectTracker(TrackerConfig(n_init=1, max_age=5))
    for _ in range(3):
        trk.update([det(100, 100)])
    tid = trk.tracks[0].track_id
    for _ in range(3):
        trk.update([])
    trk.update([det(100, 100)])
    assert trk.tracks[0].track_id == tid
    for _ in range(7):
        trk.update([])
    assert trk.tracks == []
