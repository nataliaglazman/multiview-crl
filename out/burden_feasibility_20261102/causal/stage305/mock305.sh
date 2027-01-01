#!/bin/bash
# Stage 305: job_train.sh from start to finish on the stand-in bank, in a folder laid out like the cluster's checkout.
# Four parcels side by side; every process of the job is killed once each run has a save (a pod moved by Run:ai), and
# the same command is started again. Needs CLUSTER_ADNI_WIDTH, the cluster's stage90/adni_width.py.
#   bash mock305.sh STANDIN_BANK WORK_FOLDER
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102 C=out/burden_feasibility_20261102/causal BANK=$1 W=$2
M=$W/checkout R=$W/checkout/out/burden_feasibility_20261102
rm -rf "$W"; mkdir -p "$R"/{stage305,stage301,stage228,stage90,adni} "$M/out/regional_pilot_20261028"
cp $C/stage305/*.{py,sh,npz} "$R/stage305/"
cp $C/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp $C/stage228/{warm.py,export228.py} "$R/stage228/"
cp "$CLUSTER_ADNI_WIDTH" "$R/stage90/adni_width.py"; cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"
ln -s "$PWD/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$PWD/$p" "$M/$p"; done
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH S305_BANK=$BANK S305_STEPS=60 S305_EVERY=20 S305_SAVE=10 S305_REBUILD=20 S305_PAUSE=1
job() { exec setsid bash "$R/stage305/job_train.sh" 42 g00 g05 g06 g15 >> "$W/job.log" 2>&1; }
job & 
for i in $(seq 1200); do [ "$(ls "$R"/adni/runs/*/model_00020.pt 2> /dev/null | wc -l)" = 4 ] && break; sleep .1; done
leader=$(pgrep -f "^bash $R/stage305/job_train.sh 42" | head -1)
kill -9 -- "-$(ps -o pgid= -p "$leader" | tr -d ' ')"; wait 2> /dev/null
echo "stopped the job; still running: $(pgrep -f "$R/adni/runs" | wc -l); saves: $(ls "$R"/adni/runs/*/resume.pt | wc -l) of 4; done marks: $(ls "$R"/adni/stage305/DONE_* 2> /dev/null | wc -l)"
( job )
cd "$R/adni" && grep -E "START|done, stopping|JOB" "$W/job.log" | cut -c1-150
for l in logs/*.log; do echo "$(basename "$l" | cut -c12-21) resume lines $(grep -c '^resumed at step' "$l"), last $(grep -E '^step +[0-9]+ global' "$l" | tail -1 | cut -c1-50)"; done
echo "moved aside: $(ls preempted | wc -l); done marks: $(ls stage305/DONE_* | wc -l); curves: $(ls stage305/curves | wc -l); exports: $(ls stage305/exports | wc -l)"
python - <<'EOT'
import glob, json, numpy as np
bad = []
for c in sorted(glob.glob("stage305/curves/*.json")):
    r = json.load(open(c)); steps = sorted({0, r["stop"], 60})
    for k in steps:
        d = np.load(f"stage305/exports/adni_n4_96_geo16_{r['parcel']}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42_step{k:05d}.npz")
        m = json.loads(str(d["meta"]))
        if m["step"] != k or d["code_train"].shape != (2, 72, 32) or d["code_test"].shape != (2, 34, 32): bad.append((c, k))
    print(r["parcel"], "stop", r["stop"], "losses", [round(x["heldout_loss"], 3) for x in r["curve"]], "training loss", r["training_loss"])
print("MOCK 305", "FAILS " + str(bad) if bad else "PASSES")
EOT
