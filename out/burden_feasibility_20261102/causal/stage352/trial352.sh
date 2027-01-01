#!/bin/bash
# Stage 352: a speed trial of job_train352.sh inside one Run:ai V100: four regions side by side, 600 steps, in a folder of its own. No code is exported or read.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
export S352_ADNI=$D/adni/stage352/trial S352_CUTS=$D/adni/stage330/boxes S352_PARTNER=$D/adni S352_STEPS=600 S352_EVERY=600 S352_SAVE=300 S352_PAUSE=1
rm -rf "$S352_ADNI"; mkdir -p "$S352_ADNI"
( while sleep 5; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; done > "$S352_ADNI/gpu.txt" ) & watch=$!
bash $D/stage352/job_train352.sh 42 g04 g05 g06 g07 2>&1 | sed 's/JOB FAILED/ended (a trial has no partner of its length)/'
kill $watch
echo "GPU memory at most $(cut -d, -f1 "$S352_ADNI/gpu.txt" | sort -n | tail -1) MiB"
grep -haE "^step +600 global|^step +(0|600) held-out rec|^arm F16|^decoder built" "$S352_ADNI"/logs/*.log | cut -c1-200
python - "$S352_ADNI" "$S352_PARTNER" <<'EOT'
import glob, json, sys
for f in sorted(glob.glob(f"{sys.argv[1]}/runs/*/report.json")):
    m = json.load(open(f)); p = json.load(open(f"{sys.argv[2]}/runs/{f.split('/')[-2].replace('aerecon', 'aeenc')}/report.json"))
    a, b = m["args"], p["args"]
    print(f.split("/")[-2].split("_")[4], "differs in", sorted(k for k in set(a) | set(b) if str(a.get(k)) != str(b.get(k))), "start apart", abs(m["history"][0]["heldout"]["heldout_loss"] - p["history"][0]["heldout"]["heldout_loss"]))
EOT
echo "$(date '+%F %T') TRIAL DONE"
