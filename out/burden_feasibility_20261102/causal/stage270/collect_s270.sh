#!/bin/bash
# On the research PC. Fetch only the two aggregate files after the scoring checks.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage270
O=/nfs/home/nglazman/crl-2/multiview-crl/$D/adni/stage270
PY=$HOME/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$S:$D/causal/stage268:$D/causal/stage260:$D/causal/stage251:$D/causal/stage240:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:.
ssh -o BatchMode=yes aicheadnode "cd $O && test -f DONE && python3 -" <<'PY'
import json, math, pathlib, re
for name in ("score.json", "rules.txt"):
    content = pathlib.Path(name).read_text()
    if not content or re.search(r"[0-9]{3}_S_[0-9]{3,5}", content):
        raise SystemExit("Aggregate check failed")
def check(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not re.fullmatch(r"[A-Za-z_0-9]+", key):
                raise ValueError("Unexpected key")
            check(value)
    elif not isinstance(obj, (int, float)) or not math.isfinite(obj):
        raise ValueError("Expected finite aggregate scores")
check(json.loads(pathlib.Path("score.json").read_text()))
PY
for name in score.json rules.txt; do
    scp -q -o BatchMode=yes "aicheadnode:$O/$name" "$S/$name"
done
"$PY" "$S/score270.py" --read "$S/score.json" | diff -u "$S/rules.txt" -
cat "$S/rules.txt"
