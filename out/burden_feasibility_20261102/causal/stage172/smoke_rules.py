"""Stage 172's smoke, the rules text's remaining paths: takes the scorer smoke's main reads (smoke/score_smoke.json),
attaches what score() attaches from a run's report.json (curves, last, record) from stage 167's real arm B run at
seed 166 (40,000 steps, standing in for B80) and the D80 smoke run, and stage 167's described part for seed 166
(standing in for both arms), then prints rules() into smoke/rules_paths.txt. The numbers mean nothing; this checks
that every line of the rules text runs."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402

rep = json.loads((HERE / "smoke" / "score_smoke.json").read_text())
ref = json.loads((S.STAGE167 / "score.json").read_text())
runs = {"b80": S.S6.D / "runs" / "ssl_geo16pb_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100_s166",
        "d80": HERE / "smoke" / "d80_s166"}
for arm, run in runs.items():
    r = rep["arms"][arm]["166"]
    r["curves"] = S.S6.curves(run)
    r["last"] = S.S7.parcel_losses(run)
    r["record"] = S.record_reads(run, rep["entries"])
    r["described"] = ref["arms"]["b"]["166"]["described"]
out = HERE / "smoke" / "score_paths.json"
out.write_text(json.dumps(rep, indent=1) + "\n")
S.rules(out, HERE / "smoke" / "rules_paths.txt")
