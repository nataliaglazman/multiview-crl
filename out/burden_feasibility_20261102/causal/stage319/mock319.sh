#!/bin/bash
# Stage 319: job_train.sh from start to finish on made-up scans (standin319.py), on the CPU, in a folder laid out like the
# cluster's checkout. Side by side: A undisturbed; B with every process killed once both arms have a save (as when Run:ai
# moves a pod), then the same command again. B must end with A's exact weights: the resume restores the visit draws too.
#   CLUSTER_ADNI_WIDTH=the cluster's stage90/adni_width.py bash mock319.sh STANDIN WORK_FOLDER
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal T=$(realpath "$1") W=$2
M=$W/checkout R=$W/checkout/$D
rm -rf "$W"; mkdir -p "$R"/{stage319,stage301,stage228,stage90} "$M/out/regional_pilot_20261028" "$W"/{a,b}
cp "$C"/stage319/*.{py,sh} "$R/stage319/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp "$CLUSTER_ADNI_WIDTH" "$R/stage90/adni_width.py"; cp -r $D/reference "$R/reference"
ln -s "$PWD/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$PWD/$p" "$M/$p"; done
sed -i "s/PAIR_SHA/$(sha256sum "$R/stage319/pair319.py" | cut -c1-12)/; s/CURVE_SHA/$(sha256sum "$R/stage319/curve319.py" | cut -c1-12)/" "$R/stage319/job_train.sh"
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export S319_BANK=$T/bank S319_VISITS=$T/visits S319_STEPS=20 S319_EVERY=10 S319_SAVE=10 S319_REBUILD=10 S319_PAUSE=1
job() { S319_ADNI=$W/$1/adni exec setsid bash "$R/stage319/job_train.sh" 42 >> "$W/$1/job.log" 2>&1; }
mkdir -p "$W"/{a,b}/adni
job a & a=$!
job b & b=$!
for i in $(seq 600); do [ "$(ls "$W"/b/adni/runs/*/resume.pt 2> /dev/null | wc -l)" = 2 ] && break; sleep .1; done
kill -9 -- "-$b"; wait $b 2> /dev/null
echo "stopped B at $(grep -hoE '^step +[0-9]+ global' "$W"/b/adni/logs/*.log | sort -u | tail -1); done marks $(ls "$W"/b/adni/stage319/DONE_* 2> /dev/null | wc -l)"
( job b )
wait $a
for x in a b; do grep -hE "START|done, stopping|JOB" "$W/$x/job.log" | cut -c1-120 | sed "s/^/$x: /"; done
echo "B resumed: $(grep -lE '^resumed at step' "$W"/b/adni/logs/*.log | wc -l) of 2 runs; moved aside: $(ls "$W/b/adni/preempted" 2> /dev/null | wc -l)"
grep -hE "^arm |^visits: |^input: " "$W"/a/adni/logs/*.log | cut -c1-160 | sort | uniq -c
python - "$W" <<'EOT'
import glob, json, sys, numpy as np, torch
W, bad = sys.argv[1], []
for arm in "SF":
    name = f"adni_visits_{arm}_codebatch_predict0_c512_10k_j3_aeenc_scanonly_s42"
    a, b = (torch.load(f"{W}/{x}/adni/runs/{name}/model_00020.pt", map_location="cpu", weights_only=False) for x in "ab")
    same = all(torch.equal(a[k][w], b[k][w]) for k in ("model", "pool") for w in a[k] if torch.is_tensor(a[k][w]))
    curves = [json.load(open(f"{W}/{x}/adni/stage319/curves/{arm}_s42.json")) for x in "ab"]
    ok = same and curves[0] == curves[1]
    print(f"arm {arm}: restarted run has the undisturbed run's weights: {same}; same curve: {curves[0] == curves[1]}; losses",
          [round(r["loss"], 3) for r in curves[0]["curve"]], "stop", curves[0]["stop"])
    if not ok: bad.append(f"resume {arm}")
    for k in (curves[0]["stop"], 0):
        d = np.load(f"{W}/a/adni/stage319/exports/{name}_step{k:05d}.npz"); v = np.load(f"{W}/a/adni/stage319/exports/{name}_step{k:05d}_visits.npz")
        if d["code_train"].shape != (2, 72, 512) or v["code_visit1"].shape != (2, 100, 512) or json.loads(str(v["meta"]))["trained"] != (k > 0): bad.append(f"export {arm} {k}")
s, f = (torch.load(f"{W}/a/adni/runs/adni_visits_{x}_codebatch_predict0_c512_10k_j3_aeenc_scanonly_s42/model_00020.pt", map_location="cpu", weights_only=False)["model"] for x in "SF")
if all(torch.equal(s[k], f[k]) for k in s): bad.append("the arms trained the same weights")
print("MOCK 319", "FAILS " + str(bad) if bad else "PASSES")
EOT
