"""Stage 284, described checks (rules in causal/stage284/NOTES.md, written before the runs; nothing here decides).

    python causal/stage284/describe284.py > causal/stage284/describe.txt

Stage 277's describe277.py functions, unchanged, on the twenty E8 codes and R8 (its GROUPS and folder set to this
stage's): 1. what each code keeps (kernel R² per own part; the last direction must repeat a20.json); 2. finding the
other view (stage 250's top-1; E's pool exports in causal/stage284/pool/, stage 277's ten linked there); 3. the
trainer's evaluations and burden every 2,000 steps; 4. InfoNCE at steps 50 and 20,000 and wall time; 5. K20 against
R8 (Fisher, two-sided) and the exact 95% interval. Then 6: the two halves compared.
"""

import json
import sys
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage277"))
sys.path.insert(0, str(HERE))
import describe277 as X  # noqa: E402
import summary284 as R  # noqa: E402


def halves(a):
    print("== 6. The two halves: stage 277's ten (s6-s15) against this stage's ten (s16-s25), Fisher two-sided")
    for kind in ("kernel", "linear"):
        old = [a[f"e8_s{s}"][f"holds_{kind}"] for s in R.OLD_SEEDS if f"e8_s{s}" in a]
        new = [a[f"e8_s{s}"][f"holds_{kind}"] for s in R.NEW_SEEDS if f"e8_s{s}" in a]
        if not old or not new:
            continue
        k1, n1, k2, n2 = sum(old), len(old), sum(new), len(new)
        p = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
        low, high = stats.binomtest(k2, n2).proportion_ci(0.95, method="exact")
        print(f"   {kind:6s}: {k1} of {n1} against {k2} of {n2}; Fisher p = {p:.3f}; the new ten's rate {low:.2f} to "
              f"{high:.2f}; alone by rule A: {R.S7.RULE_A[R.S7.rule_a(k2)]}")
    print()


def main():
    X.GROUPS = (("e8", 8, R.SEEDS, "r8", R.R8_SEEDS),)
    X.S = HERE
    a = json.loads((HERE / "a20.json").read_text())
    X.keeps(a)
    X.other_view()
    X.curves(a)
    X.runs()
    X.chance(a)
    halves(a)


if __name__ == "__main__":
    main()
