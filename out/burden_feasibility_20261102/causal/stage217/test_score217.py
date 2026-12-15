"""Stage 217's scorer on stand-ins (no ADNI data).

1. R217's verdict on either side of .02, with an interval crossing zero.
2. End to end on stage 190's stand-in banks (a fake 1 mm bank and its 2 mm block means, centred 1 mm apart on two
   axes as the real banks are, 112 subjects), with 256 boxes made by stage 156's geometric on the 2 mm domain and a
   stage 212 report made by score212's own readout: every check passes (alignment, eight 1 mm voxels per 2 mm voxel,
   the 2 mm side reproduced exactly), the report is complete, no ID-like string appears and the rules print.
3. The checks bite: a 2 mm bank moved by one voxel stops the job on alignment, and a stage 212 read moved by .01 stops
   it on the bar.

    python test_score217.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage190"), str(HERE.parent / "stage213"), str(HERE.parent / "stage212")]
import test_score190 as T9  # noqa: E402  (puts stage190, stage179, stage156 and the repo folder on sys.path)
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402
import score212 as SC2  # noqa: E402
import score213 as S3  # noqa: E402
import score217 as SC  # noqa: E402


def test_verdict():
    assert SC.verdict(0.03, 0.01, 0.05) == "1 mm reads more"
    assert SC.verdict(0.03, -0.001, 0.06) == "no different"
    assert SC.verdict(0.01, -0.01, 0.03) == "no different"
    assert SC.verdict(-0.03, -0.05, -0.01) == "1 mm reads less"
    print("verdict: at least .02 with the interval clear of zero, either way; otherwise no different")


def build(out, misaligned=False):
    work, bank1, bank2 = T9.build(out, misaligned)
    x = np.load(bank2 / "train_t1.npy")
    domain = (x != 0).all(0)
    labels = R.geometric(domain, 256)
    np.savez_compressed(out / "parcels212.npz", domain=domain, GEO256=labels)
    z, _, _, _ = R.load_work(work)
    groups = R.column_groups()
    unique = R.unique_parts(z, groups, 6)
    targets, cols = [], {}
    for kind, src in (("raw", z), ("unique", unique)):
        for g in S3.READ_GROUPS:
            ms = list(range(len(targets), len(targets) + len(groups[g])))
            targets += [src[:, j] for j in groups[g]]
            cols[(kind, g)] = (ms, src[:, groups[g]].var(0))
    targets = np.column_stack(targets)
    t = np.column_stack([G.standardized(targets[:, j].reshape(-1, 1))[:, 0] for j in range(targets.shape[1])])
    dom = SC2.domain_voxels(bank2, domain)
    where = R.bank_index(bank2)
    rows = np.stack([dom[where[s][0]][where[s][1]] for s in where])
    flat = labels[domain]
    reads = {}
    for c, v in SC2.parcel_names("GEO256", labels).items():
        idx = np.flatnonzero(flat == v)
        r = SC2.read_parcel(c, dom["train"][:, idx], rows[:, idx], targets)
        reads[c] = SC2.reads_of(t, r["pred"], cols)
    (out / "stage212_score.json").write_text(json.dumps({"sets": {"GEO256": {"reads": reads}}}))
    return work, bank1, bank2


def args(out, work, bank1, bank2, name, cached="stage212_score.json"):
    return [str(out / name), "--work", str(work), "--bank", str(bank2), "--bank1", str(bank1),
            "--parcels", str(out / "parcels212.npz"), "--cached212", str(out / cached), "--jobs", "6",
            "--subjects-from-bank"]


def expect_stop(argv, words):
    try:
        SC.main(argv)
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads(Path(argv[0]).read_text())["stopped"]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_verdict()
    work, bank1, bank2 = build(out)
    SC.main(args(out, work, bank1, bank2, "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    assert rep["bar_check"]["max_diff"] < 1e-9 and rep["voxels"]["1mm"] == 8 * rep["voxels"]["2mm"]
    assert set(rep["families"]) == {"2mm", "1mm"} and set(rep["r217"]) == {"MTL", "DGM"}
    assert "_S_" not in json.dumps(rep) and "rule R217:" in (out / "rules.txt").read_text()
    print(f"end to end: passes; offsets {rep['offsets']}; {rep['verdict']} (stand-in, n = 112)")
    c = json.loads((out / "stage212_score.json").read_text())
    c["sets"]["GEO256"]["reads"]["GEO256_013"]["unique"]["DGM"] += 0.01
    (out / "moved.json").write_text(json.dumps(c))
    expect_stop(args(out, work, bank1, bank2, "bad212.json", "moved.json"), "do not reproduce stage 212")
    bad = out / "misaligned"
    bad.mkdir(exist_ok=True)
    wb, b1, b2 = T9.build(bad, misaligned=True)
    (bad / "parcels212.npz").write_bytes((out / "parcels212.npz").read_bytes())
    (bad / "stage212_score.json").write_bytes((out / "stage212_score.json").read_bytes())
    expect_stop(args(bad, wb, b1, b2, "badalign.json"), "not aligned")
    print("checks bite: a moved stage 212 read and a 2 mm bank moved by one voxel each stop the job")
    print("TEST SCORE217 PASSES")
