import numpy as np, pytest
from spatial_persona import lipsync as L

def test_events_cover_phonemes_and_are_monotonic():
    ps = "həlˈO"; d = [4, 2, 2, 3, 1, 6, 3]
    ev, end = L.phoneme_events(ps, d)
    assert [e[0] for e in ev] == list(ps)
    assert all(a < b for _, a, b in ev) and all(ev[i][2] == pytest.approx(ev[i + 1][1]) for i in range(len(ev) - 1))
    assert ev[0][1] == pytest.approx(4 * L.FRAME_S)

def test_duration_mismatch_is_rejected():
    with pytest.raises(ValueError): L.phoneme_events("abc", [1, 1, 1])

def test_diphthong_splits_in_two():
    segs = L.to_visemes([("A", 0.0, 0.2)])
    assert [s[0] for s in segs] == ["EH", "IY"] and segs[0][2] == pytest.approx(segs[1][1])

def test_bilabial_closes_and_vowel_opens():
    segs = L.to_visemes([("m", 0.2, 0.3), ("ɑ", 0.3, 0.5)])
    W = L.viseme_track(segs, 0.8, fps=30)
    i_m = int((0.25 - L.LEAD_S) * 30) + 1; i_a = int((0.4 - L.LEAD_S) * 30)
    assert W["compress_face"][i_m] > 0.8 and W["stretch_face"][i_a] > 0.5 and W["compress_face"][i_a] < 0.3

def test_silence_gives_neutral():
    W = L.viseme_track(L.to_visemes([(" ", 0, 1)]), 1.0)
    assert max(float(np.abs(v).max()) for k, v in W.items() if k != "happy") == 0.0
