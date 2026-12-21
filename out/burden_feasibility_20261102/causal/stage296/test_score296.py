"""Tests of stage 296's rules as score296.py codes them (causal/stage296/NOTES.md). No run is read.

    python causal/stage296/test_score296.py        (or pytest)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score296 as X  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "spot", "thickness", "temporal", "lr", "sulcal"]


def row(spot, brain=0.9, complete=False):
    """A tally row whose spot and brain reads are as given in both views."""
    r2 = [brain, 0.6, 0.6, spot, 0.7, 0.8, 0.9, 0.7]
    return {"T1": {"r2": list(r2)}, "FLAIR": {"r2": list(r2)}, "complete": complete}


def arm(label, held, brain=0.9):
    return {f"{label}_s{seed}": row(0.6 if k < held else 0.1, brain) for k, seed in enumerate(X.SEEDS)}


GOOD = [(10.0, 0.6)] * 10


def report(w9, w11, rn=None, rr=None, rn_loss=GOOD, rr_loss=GOOD, rn_brain=0.9):
    rows = {**arm("w9", w9), **arm("w11", w11)}
    losses = {}
    if rn is not None:
        rows.update(arm("rn", rn, rn_brain))
        losses["rn"] = rn_loss
    if rr is not None:
        rows.update(arm("rr", rr))
        losses["rr"] = rr_loss
    return X.verdicts(rows, NAMES, losses)


def test_words():
    assert [X.word(k) for k in (0, 2, 3, 7, 8, 10)] == [X.NOT, X.NOT, X.SOME, X.SOME, X.LEARNED, X.LEARNED]


def test_held_needs_both_views():
    one = row(0.6)
    one["FLAIR"]["r2"][3] = 0.39
    assert X.held_count([one, row(0.40), row(0.399)], NAMES, "spot") == 1


def test_names():
    assert X.run_name("w9", 6) == "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s283l_codebatch_predict0_c9_20k_s6"
    assert X.run_name("rr", 15).endswith("_s283l_g09_nb1999_codebatch_predict0_c8_20k_s15")
    assert len({X.run_name(a, s) for a in X.ARMS for s in X.SEEDS}) == 40


def test_log_reading():
    text = ("header\nstep     0 code volume R2 T1 +0.4\nstep    50 global 10.204 0.45s/step\n"
            "step 20000 global 0.575 0.31s/step\nstep 20000 code volume R2 T1 +0.85\nDONE\n")
    assert X.finished(text) and X.losses(text) == (10.204, 0.575)
    assert not X.finished(text.replace("DONE\n", "")) and not X.finished("step    50 global 9.0 0.4s/step\nDONE\n")
    assert X.losses("step   100 global 7.0 0.3s/step\n") == (None, None)


def test_r2_gaps():
    """The smallest gaps chance296.py lists pass; one step less does not."""
    for whole, region in ((0, 5), (1, 7), (2, 8), (3, 9), (4, 10), (5, 10)):
        assert X.fisher(region, whole) < X.ALPHA and X.fisher(region - 1, whole) >= X.ALPHA
    assert X.fisher(10, 6) >= X.ALPHA


def test_reading_a():
    out = report(0, 2, rn=8, rr=10)
    assert out["R3"] == X.A and out["R1"]["w11"]["word"] == X.NOT and out["R2"]["rn"]["passes"]


def test_reading_a_prime():
    assert report(1, 1, rn=5, rr=9)["R3"] == X.A2
    assert report(1, 1, rn=9, rr=9, rn_brain=0.2)["R3"] == X.A2  # Rn fails its control: only Rr counts


def test_reading_b():
    assert report(4, 8, rn=3, rr=10)["R3"] == X.B


def test_reading_c_needs_no_region():
    assert report(8, 10)["R3"] == X.C and report(9, 9, rn=10, rr=10)["R3"] == X.C


def test_region_to_be_trained():
    assert report(1, 4)["R3"] == X.TRAIN and report(8, 7)["R3"] == X.TRAIN


def test_reading_d():
    assert report(0, 1, rn=2, rr=0)["R3"] == X.DD
    assert report(1, 4, rn=0, rr=1)["R3"] == X.DD


def test_otherwise():
    assert report(1, 4, rn=10, rr=6)["R3"] == X.MORE  # 4 -> 10 passes R2
    assert report(1, 4, rn=9, rr=6)["R3"] == X.UNDECIDED  # 4 -> 9 does not
    assert report(4, 8, rn=6, rr=7)["R3"] == X.UNDECIDED


def test_control():
    bad_loss = [(10.0, 0.6)] * 9 + [(10.0, 6.0)]
    out = report(0, 0, rn=10, rr=10, rn_loss=bad_loss)
    assert not out["control"]["rn"]["passes"] and out["R1"]["rn"]["word"] == X.UNTRAINED and out["R3"] == X.A2
    both = report(0, 0, rn=10, rr=10, rn_loss=bad_loss, rr_loss=[(None, 0.5)] * 10)
    assert both["R3"].startswith(X.UNDECIDED)
    assert report(0, 0, rn=10, rr=10, rn_brain=0.39)["control"]["rn"]["brain_held"] == 0


def test_incomplete_arm_is_not_read():
    rows = {**arm("w9", 0), **{k: v for k, v in list(arm("w11", 0).items())[:9]}}
    out = X.verdicts(rows, NAMES, {})
    assert out["incomplete_arms"] == ["w11"] and out["R3"].startswith("not read")


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
    print(f"{len(tests)} tests pass")
