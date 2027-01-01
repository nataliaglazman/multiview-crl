#!/bin/bash
# Stage 330: the job scripts themselves on made-up scans, in a folder laid out like the cluster's checkout.
#   ADNI_WIDTH=<folder with the cluster's adni_width.py> bash mock330.sh cut STANDIN_ROOT CHECKOUT          job_cut.sh, killed once
#   ADNI_WIDTH=... bash mock330.sh train STANDIN_ROOT CHECKOUT WORK ARM gPP...      job_train.sh, every process killed once each
#                                                    run has a save (a pod moved by Run:ai), then the same command again
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102 C=out/burden_feasibility_20261102/causal
WHAT=$1 ROOT=$2 M=$3
R=$M/$D
echo 600 > /proc/self/oom_score_adj
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH S330_BANK=$ROOT/bank_n4_192 S330_COARSE=$ROOT/bank_n4_96
fresh() {  # the scripts as they are now
    mkdir -p "$R"/{stage330,stage301,stage228,stage90,adni} "$M/out/regional_pilot_20261028"
    cp $C/stage330/*.{py,sh,npz} "$R/stage330/"
    cp $C/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp $C/stage228/{warm.py,export228.py} "$R/stage228/"
    cp "$ADNI_WIDTH/adni_width.py" "$R/stage90/adni_width.py"; cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/"
    ln -sfn "$PWD/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
    for p in training models data eval utils; do ln -sfn "$PWD/$p" "$M/$p"; done
}
fresh
if [ "$WHAT" = cut ]; then
    log=$R/adni/stage330_cut.txt
    setsid bash "$R/stage330/job_cut.sh" > "$log" 2>&1 & pid=$!
    for i in $(seq 600); do [ "$(ls "$R"/adni/stage330/boxes/*.npy 2> /dev/null | wc -l)" -ge 80 ] && break; sleep .1; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null
    echo "killed with $(ls "$R"/adni/stage330/boxes/*.npy | wc -l) files whole, $(ls "$R"/adni/stage330/boxes/*.part 2> /dev/null | wc -l) unfinished; marked done: $(ls "$R"/adni/stage330/DONE_cut 2> /dev/null | wc -l)"
    S330_ADNI='' bash "$R/stage330/job_train.sh" F64 42 g12 | cut -c21-
    bash "$R/stage330/job_cut.sh" >> "$log" 2>&1; tail -n 1 "$log"
    bash "$R/stage330/job_cut.sh" | cut -c21-
    grep -c . "$R"/adni/stage330/logs/cut_*.log | sed 's/.*logs.//' | tr '\n' ' '; echo
    tail -n 1 "$log" | grep -q 'JOB DONE cut, 480 files' && echo "MOCK CUT 330 PASSES window330.py $(sha256sum $C/stage330/window330.py | cut -c1-12)"
    exit
fi
W=$4 ARM=$5; shift 5; n=$#
export S330_ADNI=$W/adni S330_STEPS=60 S330_EVERY=20 S330_SAVE=10 S330_REBUILD=20 S330_PAUSE=1
rm -rf "$W"; mkdir -p "$W/adni/stage330"; cp "$R/adni/stage330/DONE_cut" "$W/adni/stage330/"; ln -s "$(realpath "$R/adni/stage330/boxes")" "$W/adni/stage330/boxes"
A=$W/adni O=$W/adni/stage330
setsid bash "$R/stage330/job_train.sh" "$ARM" 42 "$@" >> "$W/job.log" 2>&1 & pid=$!
for i in $(seq 3000); do [ "$(ls "$A"/runs/*/model_00020.pt 2> /dev/null | wc -l)" = $n ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null
echo "stopped the job; still running: $(pgrep -f "$A/runs" | wc -l); saves: $(ls "$A"/runs/*/resume.pt | wc -l) of $n; done marks: $(ls "$O"/DONE_*g?? "$O"/DONE_*_s* 2> /dev/null | wc -l)"
bash "$R/stage330/job_train.sh" "$ARM" 42 "$@" >> "$W/job.log" 2>&1
grep -E "START|done, stopping|JOB" "$W/job.log" | cut -c1-170
for l in "$A"/logs/*.log; do echo "$(basename "$l" | cut -d_ -f4,5) resume lines $(grep -c '^resumed at step' "$l"), last $(grep -E '^step +[0-9]+ global' "$l" | tail -1 | cut -c1-50)"; done
echo "moved aside: $(ls "$A/preempted" | wc -l); done marks: $(ls "$O"/DONE_*_s42 | wc -l); curves: $(ls "$O/curves" | wc -l); exports: $(ls "$O/exports" | wc -l)"
before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); bash "$R/stage330/job_train.sh" "$ARM" 42 "$@" | tail -n 1 | cut -c21-
[ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a third start changes nothing"
python - "$O" "$ARM" "$n" <<'EOT'
import glob, json, sys
import numpy as np
o, arm, n = sys.argv[1:]
bad, curves = [], sorted(glob.glob(f"{o}/curves/{arm}_*_s42.json"))
for c in curves:
    r = json.load(open(c)); steps = sorted({0, r["stop"], 60}); codes = []
    for k in steps:
        d = np.load(f"{o}/exports/adni_n4_192_{arm}_{r['region']}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42_step{k:05d}.npz")
        m = json.loads(str(d["meta"])); codes.append(d["code_val"])
        if m["step"] != k or d["code_train"].shape != (2, 72, 32) or d["code_test"].shape != (2, 34, 32) or not m["bank"].endswith("bank_n4_192"): bad.append((c, k))
    if any(np.allclose(codes[0], x) for x in codes[1:]): bad.append((c, "trained = untrained"))
    print(r["region"], "stop", r["stop"], "losses", [round(x["heldout_loss"], 3) for x in r["curve"]], "training loss", r["training_loss"])
if len(curves) != int(n): bad.append(f"{len(curves)} curves")
print(f"MOCK TRAIN 330 {arm}", "FAILS " + str(bad) if bad else "PASSES")
EOT
