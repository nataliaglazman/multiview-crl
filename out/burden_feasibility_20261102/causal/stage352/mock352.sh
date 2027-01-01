#!/bin/bash
# Stage 352: job_train352.sh on made-up scans (stage 330's standin330.py) in a folder laid out like the cluster's checkout. The contrastive partner is trained first by
# stage 330's own job; then this stage's job is killed after a save (a pod moved by Run:ai), started again and a third time.
#   bash mock352.sh WORK ADNI_WIDTH.py gPP...
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 AW=$2; shift 2; n=$#
echo 600 > /proc/self/oom_score_adj
export PATH=$(dirname $PY):$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R"/{stage352,stage330,stage301,stage228,stage90,adni} "$M/out/regional_pilot_20261028"
cp "$C"/stage352/{regions352.py,curve352.py,job_train352.sh} "$R/stage352/"; cp "$C"/stage330/*.{py,sh,npz} "$R/stage330/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp "$AW" "$R/stage90/adni_width.py"; cp -r $D/reference "$R/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -sfn "$ROOT/$p" "$M/$p"; done
A=$R/adni O=$R/adni/stage352
[ -e "$A/bank_n4_96/test_ids.npy" ] || PYTHONPATH=$R/stage330 $PY "$R/stage330/standin330.py" "$A" 64 34 34 || exit 1
[ -e "$A/stage330/DONE_cut" ] || { mkdir -p "$A/stage330/logs"; bash "$R/stage330/job_cut.sh" | tail -n 1; }
rm -rf "$A"/runs "$A"/logs "$A"/stage330/{ckpt,exports,curves} "$A"/stage330/DONE_F16* "$O" "$W/job.log"
export S330_STEPS=100 S330_EVERY=20 S330_SAVE=10 S330_REBUILD=20 S330_PAUSE=1 S352_STEPS=100 S352_EVERY=20 S352_SAVE=10 S352_REBUILD=20 S352_PAUSE=1
bash "$R/stage330/job_train.sh" F16 42 "$@" | tail -n 1
setsid bash "$R/stage352/job_train352.sh" 42 "$@" >> "$W/job.log" 2>&1 & pid=$!
for i in $(seq 3000); do [ "$(ls "$A"/runs/*aerecon*/model_00020.pt 2> /dev/null | wc -l)" = $n ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null
echo "stopped the job; saves $(ls "$A"/runs/*aerecon*/resume.pt | wc -l) of $n; done marks $(ls "$O"/DONE_* 2> /dev/null | wc -l)"
bash "$R/stage352/job_train352.sh" 42 "$@" >> "$W/job.log" 2>&1
cut -c1-200 "$W/job.log" | grep -E "START|done, own|JOB|stage 352"
echo "resume lines $(cat "$A"/logs/*aerecon*.log | grep -c '^resumed at step')"
before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); bash "$R/stage352/job_train352.sh" 42 "$@" | tail -n 1 | cut -c21-
[ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a third start changes nothing"
# a partner with another setting, or another start, is refused
p=$(ls -d "$A"/runs/*_F16_"$1"_*aeenc*); cp "$p/report.json" "$W/report.json"
for change in 's/"jitter": "3.0"/"jitter": "6.0"/' 's/"heldout_loss": [0-9.]*/"heldout_loss": 9.9/'; do
    rm -f "$O/DONE_F16_$1_s42"; sed -i "$change" "$p/report.json"; bash "$R/stage352/job_train352.sh" 42 "$1" | grep -E "differ|start as" | cut -c1-200; [ ! -e "$O/DONE_F16_$1_s42" ] && echo refused; cp "$W/report.json" "$p/report.json"
done
bash "$R/stage352/job_train352.sh" 42 "$1" | tail -n 1 | cut -c21-
cd "$M" && PYTHONPATH=$D/stage301:$D:out/regional_pilot_20261028/shim:. $PY - "$A" "$n" <<'EOT'
import glob, json, sys
import numpy as np, torch
a, n = sys.argv[1], int(sys.argv[2])
import warm
bad, curves = [], sorted(glob.glob(f"{a}/stage352/curves/*.json"))
for f in curves:
    c = json.load(open(f)); g = c["region"]; codes = {}
    run = f"{a}/runs/adni_n4_192_F16_{g}_codebatch_predict0_c32_20k_j3_aerecon_scanonly_s42"
    d = torch.load(f"{run}/model_00100.pt", map_location="cpu", weights_only=False)["recon"]["decoders"]
    r = torch.nn.ModuleList(warm.ReconDecoder(32, 96) for _ in range(2)); r.load_state_dict(d)
    if tuple(r[0](torch.zeros(1, 32)).shape) != (1, 1, 96, 96, 96): bad.append((g, "decoder"))
    for k in sorted({c["own"], c["partner"], 100}):
        e = np.load(f"{a}/stage352/exports/{run.split('/')[-1]}_step{k:05d}.npz"); m = json.loads(str(e["meta"])); codes[k] = e["code_val"]
        if m["step"] != k or e["code_train"].shape != (2, 64, 32) or not m["bank"].endswith("bank_n4_192"): bad.append((g, k))
    # rebuilt by hand from the last checkpoint: the exported code is the network's
    if c["start"][0] != c["start"][1]: bad.append((g, "start", c["start"]))
    if not c["training"]["last"] < c["training"]["first"]: print("note: loss", c["training"])
    print(g, "own", c["own"], "partner", c["partner"], "held-out", c["curve"], "training", c["training"], "start", c["start"])
if len(curves) != n: bad.append(f"{len(curves)} curves")
print("MOCK TRAIN 352", "FAILS " + str(bad) if bad else "PASSES")
EOT
