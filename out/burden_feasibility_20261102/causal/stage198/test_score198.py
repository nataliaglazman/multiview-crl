"""Stage 198's counts and scorer on stand-ins (no ADNI data).

1. tissue_counts on a made-up scan with three known tissues (fluid, grey, white intensities -1, 0, 1 plus noise): the
   counts in each mask match the known voxel counts within 3%, and the mixture converges.
2. End to end on stage 197's stand-in builder (a fake 2 mm bank on a 40^3 grid, seven fake crops, a fake stage 156 work
   folder and its cached ANAT step A): score198.py runs with --subjects-from-bank and its rules print. The report must
   hold every part, every mixture must converge, and no ID-like string may appear. The VENT check is computed but not
   enforced at n = 112.
3. R198's verdicts on either side of the .05 gain, on made-up reads.

    python test_score198.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PATH = [str(HERE), str(HERE.parent / "stage197"), str(HERE.parent / "stage179"), str(HERE.parent / "stage156"),
        str(HERE.parents[1])]
sys.path[:0] = PATH
import score198 as SC  # noqa: E402
import test_score197 as T7  # noqa: E402


def test_counts():
    rng = np.random.default_rng(198)
    grid = np.indices((30, 30, 30)) - 14.5
    r = np.sqrt((grid ** 2).sum(0))
    tissue = np.full(r.shape, -1)  # outside
    tissue[r < 13] = 2  # white
    tissue[(r >= 9) & (r < 13) & (grid[0] > 0)] = 1  # grey
    tissue[r < 4] = 0  # fluid
    x = np.where(tissue >= 0, tissue - 1.0 + 0.08 * rng.standard_normal(r.shape), 0.0)
    x[tissue < 0] = 0.0
    masks = [r < 13, grid[0] > 0, r < 6]
    counts, converged, means = SC.tissue_counts(x, masks)
    assert converged and np.all(np.diff(means) > 0)
    for m, row in zip(masks, counts):
        want = [((tissue == k) & m).sum() for k in range(3)]
        assert np.allclose(row, want, rtol=0.03, atol=3), (row, want)
    print("tissue counts: match the known voxel counts; the mixture converges")


def test_end_to_end(out):
    bank, work = T7.build(out)
    SC.VENT_CHECK = -1.0
    SC.main([str(out / "score.json"), "--work", str(work), "--bank", str(bank), "--crops", str(out / "crops_anat.npz"),
             "--cached156", str(out / "stage156_score.json"), "--jobs", "8", "--subjects-from-bank"])
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    for part in ("counts", "counts_dilated", "intensity", "r198", "checks", "mixtures", "voxels", "dilated_pairs"):
        assert part in rep, f"the report lacks {part}"
    assert rep["mixtures"]["converged"] == rep["mixtures"]["of"] == 112
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    print("end to end: passes;", rep["r198"]["verdict"], "(stand-in, n = 112)")


def test_verdicts():
    def rep(mt, dg):
        counts = {"MT": {"unique": {"MTL": mt}}, "DG": {"unique": {"DGM": dg}}}
        inten = {"MT": {"T1": {"unique": {"MTL": 0.08}}, "FLAIR": {"unique": {"MTL": 0.04}}},
                 "DG": {"T1": {"unique": {"DGM": 0.14}}, "FLAIR": {"unique": {"DGM": 0.06}}}}
        return SC.summarize(counts, inten)["verdict"]

    assert rep(0.14, 0.20) == "counting reads more of this anatomy"  # gains .06 and .06
    assert rep(0.14, 0.18) == "partly (MT-MTL)"
    assert rep(0.12, 0.20) == "partly (DG-DGM)"
    assert rep(0.12, 0.10) == "it does not"
    print("verdicts: pass on either side of the .05 gain")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_counts()
    test_verdicts()
    test_end_to_end(out)
    print("TEST SCORE198 PASSES")
