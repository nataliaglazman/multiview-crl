"""Stage 326, described only: the spot by training step in the first part (g01 and g09 side by side, both kinds of batches, seeds 6-10) and in the
whole-brain codes of the same seeds with both kinds of batches, with the official reader (read326.py). The reads at 20,000, 40,000 and 50,000 steps
are the first part's own (run/first_reads_s326a40.json) and the early looks' (course/whole_early.json, course/whole_early_random.json); this adds
steps 10,000 and 30,000.

    python causal/stage326/course_first326.py            -> course/first_course.json (kept reads are not read again)"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import first326 as F  # noqa: E402

L, Q, TAG, NEW = F.L, F.Q, "s326a40", (10000, 30000)

if __name__ == "__main__":
    names, own, _ = Q.people(L.D / f"bank_causal_nofield_fixedpos_{TAG}")
    want = {f"pair {kind} s{s} @{step}": (F.runs(TAG, kind, s), step, [8, 8]) for kind in L.R.KINDS for step in NEW for s in L.FIVE}
    want |= {f"whole {kind} s{s} @{step}": ([L.run_name(TAG, kind, 11, s)], step, [11]) for kind in L.R.KINDS for step in NEW for s in L.FIVE}
    out = L.HERE / "course" / "first_course.json"
    kept = [L.HERE / "run" / f"first_reads_{TAG}.json", L.HERE / "course" / "whole_early.json", L.HERE / "course" / "whole_early_random.json", out]
    out.write_text(json.dumps({k: v for p in kept if p.exists() for k, v in json.loads(p.read_text()).items() if k.startswith(("pair ", "whole "))}))
    reads = Q.read_all(want, L.Codes(L.HERE / "bundles", own, names), own, out)
    print(len(reads), "reads")
