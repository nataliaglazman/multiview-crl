#!/bin/bash
# Stage 233: run job_train.sh's export steps end to end on a stand-in bank (no ADNI data), CPU only. adni_width.py is
# the cluster's copy (04369a9e05ec), first on the path.
#  - H: train 4 steps on half the stand-in's training rows (--train-rows, checkpoints at 2 and 4), export the run with
#    export233.py, build the mid-run folder as the job does (report.json + model_00002.pt as model.pt) and export that.
#    Both exports must say the gauge was recomputed over the listed rows and hold codes for every subject of every
#    split. A copy of the run's report without the rows exports with the whole split's gauge: its codes must differ.
#  - The whole split: a run of this copy without the option, exported by export233.py and by stage 220's export220.py
#    (each with its own warm.py first on the path, as the job runs them), must give the same codes.
#  - CV's step-10,000 export: a run of stage 220's copy, its mid-run folder exported by export220.py exactly as the job
#    exports CV's.
#   bash causal/stage233/check_export.sh > causal/stage233/check_export.txt 2>&1
set -euo pipefail
S=/tmp/claude-9972/-home-ng24-projects-multiview-crl/31465f16-22bd-44bf-8260-b28682e3a732/scratchpad/s233
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
PY=$HOME/miniconda3/envs/monai_env/bin/python
T=$S/exporttest
rm -rf "$T"; mkdir -p "$T/bank" "$T/stage90" "$T/runs" "$T/exports" "$T/exports_10k" "$T/exports_whole" \
    "$T/exports_whole220" "$T/cv_exports_10k" "$T/cv_runs_10k"
cp "$S/adni_width_cluster.py" "$T/stage90/adni_width.py"
[ "$(sha256sum "$T/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "not the cluster's adni_width.py"; exit 1; }
for f in "$S"/smoke/bank/*.npy; do ln -s "$f" "$T/bank/$(basename "$f")"; done
for key in t1_04 flair t1_04_res flair_res; do ln -s "$S/smoke/bank/val_$key.npy" "$T/bank/test_$key.npy"; done
"$PY" - "$T/bank" "$T/half_rows.npy" <<'EOF'
import sys
import numpy as np
bank = sys.argv[1]
for split in ("train", "val", "test"):
    n = np.load(f"{bank}/{split}_t1_04.npy", mmap_mode="r").shape[0]
    np.save(f"{bank}/{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))
    print(split, n)
n = np.load(f"{bank}/train_t1_04.npy", mmap_mode="r").shape[0]
np.save(sys.argv[2], np.sort(np.random.default_rng(233).choice(n, n // 2, replace=False)).astype(np.int64))
EOF
P233=$D/causal/stage233:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
P220=$D/causal/stage220:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
COMMON=(--pool tail --t1key t1_04 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints --device cpu)
H=adni_n4_96_codebatch_predict1_c20_20k_j3_half_s42
W=adni_n4_96_codebatch_predict1_c20_20k_j3_whole_s42
CV=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s42
PYTHONPATH=$P233 "$PY" "$D/causal/stage233/warm.py" "$T/bank" "$T/runs/$H" cold 4 2 "${COMMON[@]}" \
    --train-rows "$T/half_rows.npy" --seed 42 > "$T/$H.log" 2>&1
PYTHONPATH=$P233 "$PY" "$D/causal/stage233/warm.py" "$T/bank" "$T/runs/$W" cold 4 2 "${COMMON[@]}" --seed 42 \
    > "$T/$W.log" 2>&1
PYTHONPATH=$P220 "$PY" "$D/causal/stage220/warm.py" "$T/bank" "$T/runs/$CV" cold 4 2 "${COMMON[@]}" --seed 42 \
    > "$T/$CV.log" 2>&1
for r in $H $W $CV; do grep -qE '^(TEST|DONE)' "$T/$r.log" || { echo "$r did not finish training"; tail "$T/$r.log"; exit 1; }; done
grep -h '^training rows' "$T/$H.log"
# H: final and mid-run exports, as job_train.sh makes them
PYTHONPATH=$P233 "$PY" "$D/causal/stage233/export233.py" "$T/exports" "$T/runs/$H" > "$T/export_H.log" 2>&1
K=$T/runs/${H}_step10k
mkdir -p "$K"
cp "$T/runs/$H/report.json" "$K/report.json"
cp "$T/runs/$H/model_00002.pt" "$K/model.pt"
PYTHONPATH=$P233 "$PY" "$D/causal/stage233/export233.py" "$T/exports_10k" "$K" > "$T/export10k_H.log" 2>&1
# H's report without its rows: the whole split's gauge
G=$T/runs/${H}_wholegauge
mkdir -p "$G"
cp "$T/runs/$H/model.pt" "$G/model.pt"
"$PY" - "$T/runs/$H/report.json" "$G/report.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
r.pop("train_rows")
r["args"]["train_rows"] = "None"
json.dump(r, open(sys.argv[2], "w"))
EOF
PYTHONPATH=$P233 "$PY" "$D/causal/stage233/export233.py" "$T/exports" "$G" > "$T/export_Hwhole.log" 2>&1
# the whole split: export233.py and export220.py on the same run
PYTHONPATH=$P233 "$PY" "$D/causal/stage233/export233.py" "$T/exports_whole" "$T/runs/$W" > "$T/export_W233.log" 2>&1
PYTHONPATH=$P220 "$PY" "$D/causal/stage220/export220.py" "$T/exports_whole220" "$T/runs/$W" > "$T/export_W220.log" 2>&1
# CV's step-10,000 export, as job_train.sh makes it (a folder under adni/stage233/cv_runs_10k, export220.py)
CK=$T/cv_runs_10k/${CV}_step10k
mkdir -p "$CK"
cp "$T/runs/$CV/report.json" "$CK/report.json"
cp "$T/runs/$CV/model_00002.pt" "$CK/model.pt"
PYTHONPATH=$P220 "$PY" "$D/causal/stage220/export220.py" "$T/cv_exports_10k" "$CK" > "$T/export10k_CV.log" 2>&1
for f in "$T/exports/$H.npz" "$T/exports_10k/${H}_step10k.npz" "$T/exports/${H}_wholegauge.npz" \
    "$T/exports_whole/$W.npz" "$T/exports_whole220/$W.npz" "$T/cv_exports_10k/${CV}_step10k.npz"; do
    test -f "$f" || { echo "missing export: $f"; tail -n 20 "$T"/export*.log; exit 1; }
done
echo "gauge lines:"
for l in export_H export10k_H export_Hwhole export_W233 export_W220 export10k_CV; do
    echo "  $l: $(grep -c '^gauge recomputed over 32 listed training rows of 64' "$T/$l.log") listed-rows gauge line(s)"
done
[ "$(grep -c '^gauge recomputed over 32 listed training rows of 64' "$T/export_H.log")" = 1 ]
[ "$(grep -c '^gauge recomputed over 32 listed training rows of 64' "$T/export10k_H.log")" = 1 ]
! grep -q '^gauge recomputed' "$T/export_Hwhole.log" "$T/export_W233.log" "$T/export_W220.log" "$T/export10k_CV.log"
"$PY" - "$T" "$H" "$W" "$CV" <<'EOF'
import json, sys
import numpy as np
t, h, w, cv = sys.argv[1:5]
z = {"H": f"{t}/exports/{h}.npz", "H10": f"{t}/exports_10k/{h}_step10k.npz", "Hwhole": f"{t}/exports/{h}_wholegauge.npz",
     "W233": f"{t}/exports_whole/{w}.npz", "W220": f"{t}/exports_whole220/{w}.npz",
     "CV10": f"{t}/cv_exports_10k/{cv}_step10k.npz"}
z = {k: np.load(v) for k, v in z.items()}
ids = {s: z["H"][f"ids_{s}"] for s in ("train", "val", "test")}
for name, e in z.items():
    meta = json.loads(str(e["meta"]))
    shapes = {k: e[k].shape for k in e.files if k.startswith("code")}
    finite = all(np.isfinite(e[k]).all() for k in e.files if k.startswith("code"))
    same_ids = all(np.array_equal(e[f"ids_{s}"], ids[s]) for s in ids)
    assert finite and same_ids and shapes == {"code_train": (2, 64, 20), "code_val": (2, 32, 20),
                                              "code_test": (2, 32, 20)}, (name, shapes, finite, same_ids)
    print(name, "step", meta["step"], "run", meta["run"], shapes, "finite", finite, "same subjects", same_ids)
codes = [k for k in z["H"].files if k.startswith("code")]
gap = lambda a, b: max(float(np.abs(z[a][k] - z[b][k]).max()) for k in codes)
print("H final and mid-run codes differ by", gap("H", "H10"))
print("H with the listed rows' gauge and with the whole split's differ by", gap("H", "Hwhole"))
print("the whole-split run exported by export233.py and by export220.py differ by", gap("W233", "W220"))
assert json.loads(str(z["H"]["meta"]))["step"] == 4 and json.loads(str(z["H10"]["meta"]))["step"] == 2
assert json.loads(str(z["CV10"]["meta"]))["step"] == 2
assert gap("H", "H10") > 0 and gap("H", "Hwhole") > 0 and gap("W233", "W220") == 0
EOF
echo "EXPORT PATH PASSES"
