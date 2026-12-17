"""Stage 225 amendment A2's scorer (A1's, with --no-biomarkers) on stand-ins (no ADNI data): the drop rule removes the variable whose removal adds
the most complete cases, the 40% cut keeps what the 70% cut drops, and the scorer runs end to end on stage 213's
stand-in world with --coverage .40 (the biomarker edges are reported).

    python test_score225_a1.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_score225 as T  # noqa: E402  (stage 225's stand-ins and paths)
import score225_a2 as SC  # noqa: E402

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(0)
    n = 1000
    labels = rng.standard_normal((n, len(T.LAB)))
    for name in ("ptau217", "ab42_40", "nfl", "gfap"):
        labels[450:, T.LAB.index(name)] = np.nan            # plasma on rows 0-449 (45%)
    for name in ("tau_meta_temporal", "tau_entorhinal"):
        labels[:, T.LAB.index(name)] = np.nan
        labels[350:900, T.LAB.index(name)] = rng.standard_normal(550)  # tau PET on rows 350-899 (55%)
    for name in ("csf_abeta42", "csf_ptau", "csf_tau"):
        labels[300:, T.LAB.index(name)] = np.nan            # CSF 30%
    base = np.column_stack([rng.normal(73, 7, n), rng.integers(0, 2, n)])
    clin, ok, observed, dropped = SC.clinical_table(labels, T.LAB, base, coverage=0.40, min_cases=300)
    # both panels in: 100 cases; without the tau PET panel 450; without the plasma panel 550 -> plasma goes, as a panel
    assert "tau_meta_temporal" in clin and "tau_entorhinal" in clin and not any(k in clin for k in
                                                                                 ("ptau217", "ab42_40", "nfl", "gfap"))
    assert "csf_tau" not in clin and ok.sum() == 550, (ok.sum(), dropped)
    clin2, ok2, _, _ = SC.clinical_table(labels, T.LAB, base, coverage=0.40, min_cases=90)
    assert "ptau217" in clin2 and "tau_entorhinal" in clin2 and ok2.sum() == 100
    print(f"drop rule: whole panels, the one whose removal adds most cases (plasma's four; {int(ok.sum())} cases); "
          "both stay when the floor allows; CSF out at 40%")
    bank, work = T.build(out)
    argv = T.args(out, work, "score_same.json") + ["--coverage", "0.40", "--no-biomarkers"]
    SC.main(argv)
    SC.main(["rules", str(out / "score_same.json"), "--summary", str(out / "rules_same.txt")])
    rep = json.loads((out / "score_same.json").read_text())
    assert "stopped" not in rep and rep["coverage"] == 0.40 and "biomarker_edges" in rep
    assert not any(c in SC.TIER1 for c in rep["clinical"]["kept"]) and rep["amendment"] == "A2"
    assert rep["biomarkers_left_out"], rep.get("biomarkers_left_out")
    assert "_S_" not in json.dumps(rep) and "edges with a biomarker end" in (out / "rules_same.txt").read_text()
    print(f"end to end: passes; kept {rep['clinical']['kept']} on {rep['clinical']['subjects']} cases (stand-in, n = 112)")
    print("TEST SCORE225 A2 PASSES")
