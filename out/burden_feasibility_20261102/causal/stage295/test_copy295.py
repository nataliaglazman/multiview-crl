"""Tests of copy295.py (gate G3) and of score295.gate_g3, on stand-in logs.
  python causal/stage295/test_copy295.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import copy295 as C  # noqa: E402
import score295 as X  # noqa: E402

NAME = C.run_name("a40", 8, 6)
COPY_HEAD = f"2026-12-22 03:00:00 {NAME} on pod-b: stage301/warm.py out/x cold 20000 2000 --seed 6 --resume-every 1000"
OLD_HEAD = f"2026-12-21 23:44:00 {NAME} on pod-a: warm.py out/x cold 20000 2000 --seed 6"


def lines(upto, loss=lambda s: 10 - s / 5000, pace="0.50", evaluation=True):
    out = ["step     0 code volume R2 T1 +0.103 FLAIR +0.354 | GAP +0.382 +0.426 | {}",
           "step     1 code neighbourhoods rebuilt, spread {'anatomy': 0.764}"]
    for step in range(50, upto + 1, 50):
        out.append(f"step {step:>5} global {loss(step):.3f} predict 0.200 {pace}s/step")
        if evaluation and step % 2000 == 0:
            out.append(f"step {step:>5} code volume R2 T1 +0.500 FLAIR +0.400 | GAP +0.5 +0.4 | {{'global': {loss(step)!r}}}")
    return out


def tree(final, asides):
    root = Path(tempfile.mkdtemp(prefix="copy295_"))
    (root / "logs").mkdir()
    (root / "logs" / f"{NAME}.log").write_text("\n".join(final) + "\n")
    for i, old in enumerate(asides):
        folder = root / "stage295" / "aside" / f"{NAME}_1222_00270{i}"
        folder.mkdir(parents=True)
        (folder / f"{NAME}.log").write_text("\n".join(old) + "\n")
    return root


def test_names():
    for letter in C.LETTERS:
        for units in C.WIDTHS:
            for seed in C.SEEDS:
                assert C.run_name(letter, units, seed) == X.run_name(letter, units, seed)
    assert tuple(X.DOSE) == C.LETTERS and X.WIDTHS == C.WIDTHS and X.SEEDS == C.SEEDS


def test_parse():
    got = C.parse("\n".join(lines(2000)) + "\nstep  2050 global 9.5")  # the last line is cut short: left out
    assert got[("loss", 50)] == "global 9.990 predict 0.200"
    assert ("evaluation", 0) in got and ("evaluation", 2000) in got and ("neighbourhoods", 1) in got
    assert ("loss", 2050) not in got
    cut = C.parse("step  2000 code volume R2 T1 +0.500 FLAIR +0.4")  # an evaluation line without its end
    assert cut == {}
    assert C.parse("\0\0step    50 global 1.000 predict 0.2 0.4s/step") == {}  # read() strips NUL bytes, parse does not


def test_trainer_and_finished():
    assert C.trainer(COPY_HEAD + "\nx") == "copy" and C.trainer(OLD_HEAD) == "recipe" and C.trainer("x") == "unknown"
    text = "\n".join([COPY_HEAD] + lines(20000) + ["DONE"])
    assert C.finished(text, 20000) and not C.finished(text.replace("DONE", ""), 20000)


def test_same_passes_and_pace_is_ignored():
    root = tree([COPY_HEAD] + lines(20000) + ["DONE"], [[OLD_HEAD] + lines(3450, pace="0.86")])
    got = C.check(root, [NAME])
    assert got["passes"] and got["copy_runs"] == [NAME] and not got["differ"] and not got["uncompared"]
    pair = next(iter(got["runs"][NAME]["pairs"].values()))
    assert pair["last_step"] == 3450 and pair["lines"] == 2 + 69 + 1  # steps 0 and 1, 69 loss lines, one evaluation
    assert "up to step 3450" in got["note"]


def test_a_difference_fails():
    old = [OLD_HEAD] + lines(3450, loss=lambda s: 10 - s / 5000 + (0.001 if s == 1500 else 0))
    got = C.check(tree([COPY_HEAD] + lines(20000) + ["DONE"], [old]), [NAME])
    assert not got["passes"] and "loss line at step 1500" in got["differ"][0]


def test_short_span_fails_and_none_is_named():
    final = [COPY_HEAD] + lines(20000) + ["DONE"]
    assert not C.check(tree(final, [[OLD_HEAD] + lines(900)]), [NAME])["passes"]  # compared, but not to step 1,000
    got = C.check(tree(final, []), [NAME])
    assert not got["passes"] and got["uncompared"] == [NAME]
    by_copy = C.check(tree(final, [[COPY_HEAD] + lines(3000)]), [NAME])  # an earlier log by the copy is no evidence
    assert by_copy["uncompared"] == [NAME]


def test_no_copy_run_passes():
    got = C.check(tree([OLD_HEAD] + lines(20000) + ["DONE"], []), [NAME])
    assert got["passes"] and got["copy_runs"] == [] and "no run" in got["note"]
    unfinished = C.check(tree([COPY_HEAD] + lines(5000), []), [NAME])
    assert unfinished["passes"] and unfinished["copy_runs"] == []


def test_early_reads_unfinished_runs():
    root = tree([COPY_HEAD] + lines(2500), [[OLD_HEAD] + lines(3450)])
    assert C.check(root, [NAME])["copy_runs"] == []
    got = C.check(root, [NAME], early=True)
    assert got["passes"] and got["copy_runs"] == [NAME] and "so far" in got["note"] and "up to step 2500" in got["note"]


def test_a_gap_is_not_a_difference_and_saves_are_counted():
    final = [COPY_HEAD] + lines(20000) + ["DONE"]
    final = [l for l in final if not l.startswith("step  1200 ") and not l.startswith("step  1250 ")]
    final.insert(30, "2026-12-22 04:00:00 stopped after the save at step 1000; continued on pod-c (A100) by stage 301's "
                     "run_resumable.sh")
    got = C.check(tree(final, [[OLD_HEAD] + lines(3450)]), [NAME])
    assert got["passes"] and got["continued"] == {NAME: 1}
    assert next(iter(got["runs"][NAME]["pairs"].values()))["lines"] == 2 + 69 + 1 - 2
    assert "continued 1 times" in C.show(got)


def test_gate_g3_in_the_scorer():
    keep = X.S, X.log_text
    try:
        X.S = Path(tempfile.mkdtemp(prefix="g3_"))
        (X.S / "run").mkdir()
        X.log_text = lambda name: OLD_HEAD + "\nDONE"
        assert X.gate_g3()["passes"]  # no copy-trained run and no check: passes
        X.log_text = lambda name: (COPY_HEAD if name == NAME else OLD_HEAD) + "\nDONE"
        assert not X.gate_g3()["passes"]  # a copy-trained run and no check
        check = {"passes": True, "note": "1 runs", "copy_runs": [NAME]}
        (X.S / "run" / "copy_check.json").write_text(json.dumps(check))
        assert X.gate_g3()["passes"]
        (X.S / "run" / "copy_check.json").write_text(json.dumps({**check, "copy_runs": []}))
        assert not X.gate_g3()["passes"]  # the check does not cover the run
        (X.S / "run" / "copy_check.json").write_text(json.dumps({**check, "passes": False}))
        assert not X.gate_g3()["passes"]
    finally:
        X.S, X.log_text = keep


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
    print(f"{len(tests)} tests pass")
