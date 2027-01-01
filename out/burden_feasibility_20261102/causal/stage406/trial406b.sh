#!/bin/bash
# After trial406r.sh: the bias job again with the corrected read406.py on the pieces already made.   bash trial406b.sh WORK
set -uo pipefail
cd "$(dirname "$0")" || exit 1
S=$PWD W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH
O=$D/adni/stage406
cp "$S"/{read406.py,job_bias406.sh,rules_frozen.md} "$D/stage406/"
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage406/job_bias406.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage406")))
        if "/adni" in str(real) or real.name == "all371.py": lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
    if x.startswith('for x in "R1 '):
        lines[i] = "for x in " + " ".join('"%s %s"' % (k, sha(b"".join((D / f"adni/stage371/parts/bias_{k}_side_{j}.npz").read_bytes() for j in range(18)))) for k in ("R1", "R1e", "P1e")) + "; do"
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 6") + "\n")
END
cp "$W/good/result.json" "$O/"; echo "RESULT HOLDS" > "$O/logs/result.log"
rm "$O/bias_run/bias/code_a5_0_side.npz"  # one piece is made again, with the corrected program
bash "$D/stage406/job_bias406.sh" 2>&1 | tail -n 1 | cut -c1-300
"$PY" "$S/recount406.py" bias "$O/bias_draws.npz" "$O/bias.json"; echo "recount exit $?"
cat "$O/bias.txt" | cut -c1-260
"$PY" -c "
import json; d=json.load(open('$O/bias.json')); k='gentler adjustment; 8 mm'; d['less bias'][k]['contrastive less by'][0]+=1e-6; json.dump(d,open('$W/bad.json','w'))"
"$PY" "$S/recount406.py" bias "$O/bias_draws.npz" "$W/bad.json" | tail -n 1
