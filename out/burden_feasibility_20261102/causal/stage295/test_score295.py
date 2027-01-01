"""Tests of stage 295's rules as score295.py codes them (causal/stage295/NOTES.md). No run is read.

    python causal/stage295/test_score295.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score295 as X  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]


def row(sulcal, burden=0.6, complete=True, shares=None):
    r2 = [0.9, 0.6, burden, 0.7, 0.8, 0.9, sulcal]
    lost = shares or [0, 0, 1, 0, 0, 0, 0]
    return {"T1": {"r2": list(r2), "lost_shares": list(lost)}, "FLAIR": {"r2": list(r2), "lost_shares": list(lost)},
            "complete": complete}


def make(sulcal_held, complete, lost=None, n=10):
    """A cell of n codes: the first `sulcal_held` hold sulcal, the first `complete` are complete."""
    rows = [row(0.6 if k < sulcal_held else 0.1, complete=k < complete, shares=lost) for k in range(n)]
    return X.cell(rows, NAMES)


SULCAL, BURDEN, HALF = [0, 0, .1, 0, 0, 0, .9], [0, 0, .9, 0, 0, 0, .1], [0, .3, .3, 0, 0, 0, .4]
ENDS = {(X.LOW, 8): make(0, 0), (X.LOW, 10): make(0, 0), (X.MAIN, 8): make(10, 6)}


def cells(**new):
    """cells(a10=(held10, complete10, complete8, lost), ...) -> the cells dict with the two ends."""
    out = dict(ENDS)
    for letter, (held10, complete10, complete8, lost) in new.items():
        dose = X.DOSE[letter]
        out[(dose, 10)] = make(held10, complete10)
        out[(dose, 8)] = make(10 if held10 >= 8 else held10, complete8, lost)
    return out


def test_words_and_held():
    assert [X.word(k) for k in (0, 2, 3, 7, 8, 10)] == [X.NOT, X.NOT, X.SOME, X.SOME, X.LEARNED, X.LEARNED]
    one = row(0.6)
    one["FLAIR"]["r2"][6] = 0.39
    assert X.held_count([one, row(0.40), row(0.399)], NAMES, "sulcal") == 1
    assert X.held_count([row(0.35)], NAMES, "sulcal", 0.30) == 1


def test_names():
    assert X.run_name("a10", 8, 6).endswith("_fixedpos_s295a10_abl_codebatch_predict1_c8_20k_a100_s6")
    assert len({X.run_name(l, u, s) for l in X.DOSE for u in X.WIDTHS for s in X.SEEDS}) == 80


def test_log():
    assert X.finished("x\nstep 20000 code volume\nDONE\n") and not X.finished("x\nstep 18000 code\nDONE\n")
    assert not X.finished("step 20000 code volume\n")


def test_order():
    assert X.in_order({0.05: X.NOT, 0.1: X.NOT, 0.2: X.SOME, 0.4: X.LEARNED, 1.0: X.LEARNED})
    assert not X.in_order({0.05: X.NOT, 0.1: X.SOME, 0.2: X.NOT, 0.4: X.LEARNED, 1.0: X.LEARNED})
    out = X.verdicts(cells(a10=(5, 3, 3, BURDEN), a20=(1, 0, 0, BURDEN), a40=(10, 10, 6, SULCAL)))
    assert not out["in_order"] and out["R4"] == X.ORDER


def test_qualifies():
    assert X.qualifies(make(8, 8)) and not X.qualifies(make(10, 7)) and not X.qualifies(make(7, 10))


def test_r2():
    assert X.r2([])["word"].startswith("not read")
    assert X.r2([(6, 10, 10, 10)])["word"] == X.ROOM and X.r2([(4, 10, 9, 10)])["word"] == X.ROOM
    assert X.r2([(5, 10, 9, 10)])["word"] == X.UNDECIDED  # one dose alone: not decided
    assert X.r2([(8, 10, 9, 10), (9, 10, 10, 10)])["word"] == X.NO_ROOM
    assert X.r2([(6, 10, 9, 10), (6, 10, 10, 10)])["word"] == X.ROOM


def test_r3():
    assert X.r3(make(10, 8, SULCAL)) == X.MOVED and X.r3(make(10, 6, HALF)) == X.SHARED
    assert X.r3(make(10, 6, BURDEN)) == X.STAYED and X.r3(make(10, 9, SULCAL)) == X.UNREAD
    assert X.r3(make(10, 6, [0, .6, .3, 0, 0, 0, .1])) == X.MIXED


def test_reading_general():
    out = X.verdicts(cells(a10=(1, 0, 0, BURDEN), a20=(9, 9, 4, SULCAL), a40=(10, 10, 6, SULCAL)))
    assert out["qualifying"] == [0.2, 0.4] and out["R2"]["word"] == X.ROOM and out["R4"] == X.GENERAL
    assert out["extra_dose"] is None
    shared = X.verdicts(cells(a10=(1, 0, 0, BURDEN), a20=(9, 9, 4, HALF), a40=(10, 10, 6, SULCAL)))
    assert shared["R4"].startswith(X.GENERAL) and "weaker form" in shared["R4"]


def test_reading_burden_waits_for_the_extra_dose():
    grid = cells(a10=(1, 0, 0, BURDEN), a20=(9, 9, 4, BURDEN), a40=(10, 10, 6, BURDEN))
    out = X.verdicts(grid)
    assert abs(out["extra_dose"] - (0.1 * 0.2) ** 0.5) < 1e-9 and out["R4"].startswith(X.UNDECIDED)
    assert X.verdicts(grid, extra_done=True)["R4"] == X.BURDEN


def test_no_dose_qualifies():
    out = X.verdicts(cells(a10=(0, 0, 0, BURDEN), a20=(2, 0, 0, BURDEN), a40=(6, 3, 3, BURDEN)))
    assert out["qualifying"] == [] and abs(out["extra_dose"] - 0.4 ** 0.5) < 1e-9 and out["R4"].startswith(X.UNDECIDED)


def test_the_extra_dose():
    """The dose the first reading's rule places is a63's; with it read, the rules run once more and place no other."""
    first = dict(a10=(0, 0, 0, SULCAL), a20=(0, 0, 0, SULCAL), a40=(0, 0, 0, SULCAL))
    out = X.verdicts(cells(**first))
    assert out["extra_dose"] == X.DOSE[X.EXTRA] and out["qualifying"] == []
    dose = X.DOSE[X.EXTRA]
    room = X.verdicts(cells(**first, a63=(10, 10, 6, SULCAL)), extra_done=True)
    assert room["qualifying"] == [dose] and room["R2"]["word"] == X.ROOM and room["R4"] == X.GENERAL
    assert room["extra_dose"] is None and room["in_order"]
    assert X.verdicts(cells(**first, a63=(10, 10, 6, BURDEN)), extra_done=True)["R4"] == X.BURDEN
    one = X.verdicts(cells(**first, a63=(10, 9, 5, SULCAL)), extra_done=True)  # one dose: 5 against 9 is not decided
    assert one["R2"]["word"] == X.UNDECIDED and one["R4"].startswith(X.UNDECIDED) and one["extra_dose"] is None
    some = X.verdicts(cells(**first, a63=(5, 5, 3, SULCAL)), extra_done=True)
    assert some["qualifying"] == [] and some["R4"].startswith(X.UNDECIDED) and some["extra_dose"] is None


def test_first_reading_is_compared():
    import json
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix="s295_"))
    rows = {"a40_c8_s6": row(0.1, complete=False), "m_c8_s6": row(0.7)}
    assert X.first_reading_differs(rows, folder) == ["run/first/scores.json is missing"]
    (folder / "scores.json").write_text(json.dumps({"rows": rows}))
    assert X.first_reading_differs({**rows, "a63_c8_s6": row(0.5)}, folder) == []
    assert X.first_reading_differs({**rows, "m_c8_s6": row(0.701)}, folder) == ["m_c8_s6"]
    assert X.first_reading_differs({"m_c8_s6": rows["m_c8_s6"]}, folder) == ["a40_c8_s6"]


def test_absent_and_one_dose():
    out = X.verdicts(cells(a10=(1, 0, 0, BURDEN), a20=(9, 9, 8, SULCAL), a40=(10, 10, 9, SULCAL)))
    assert out["R2"]["word"] == X.NO_ROOM and out["R4"] == X.ABSENT
    one = X.verdicts(cells(a10=(1, 0, 0, BURDEN), a20=(5, 5, 4, SULCAL), a40=(10, 9, 5, SULCAL)))
    assert one["qualifying"] == [0.4] and one["R2"]["word"] == X.UNDECIDED and one["R4"].startswith(X.UNDECIDED)


def test_lowest_dose_qualifies():
    out = X.verdicts(cells(a10=(9, 9, 3, BURDEN), a20=(10, 10, 5, SULCAL), a40=(10, 10, 6, SULCAL)))
    assert abs(out["extra_dose"] - (0.05 * 0.1) ** 0.5) < 1e-9  # between S1's dose and A10
    assert X.verdicts(cells(a10=(9, 9, 3, SULCAL), a20=(10, 10, 5, SULCAL), a40=(10, 10, 6, SULCAL)))["R4"] == X.GENERAL


def test_described():
    c = make(4, 6, BURDEN)
    assert c["sulcal_held"] == 4 and c["incomplete"] == 4 and abs(c["b"] - 0.9) < 1e-9 and c["word"] == X.SOME
    assert c["burden_where_sulcal_held"] is not None and make(0, 0)["burden_where_sulcal_held"] is None


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
    print(f"{len(tests)} tests pass")
