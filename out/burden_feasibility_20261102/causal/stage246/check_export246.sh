#!/bin/bash
# Stage 246: run the training job's export steps end to end on a stand-in bank (no ADNI data), CPU only. adni_width.py
# is the cluster's copy (04369a9e05ec), first on the path. Stage 233's check_export.sh, adapted to --extra-bank.
#  - B: train 4 steps on a main bank (40 training rows) with --extra-bank (24 rows; checkpoints at 2 and 4), export the
#    run with export246.py, build the mid-run folder as the job does (report.json + model_00002.pt as model.pt) and
#    export that. Both exports must say the gauge was recomputed over all 64 training rows and hold codes for every
#    subject of the main bank's splits (no extra row). A copy of the run's report without the extra bank exports with
#    the bank's split alone: its codes must differ.
#  - Without the option: a run of this copy on the main bank alone, exported by export246.py and by stage 233's
#    export233.py (each with its own warm.py first on the path), must give the same codes.
#   bash causal/stage246/check_export246.sh > causal/stage246/check_export.txt 2>&1
set -euo pipefail
S=/tmp/claude-9972/-home-ng24-projects-multiview-crl/9fa814cf-d6cf-49ea-89e3-e4eaa711ef57/scratchpad
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
PY=$HOME/miniconda3/envs/monai_env/bin/python
T=$S/exporttest246
rm -rf "$T"; mkdir -p "$T/main" "$T/extra" "$T/stage90" "$T/runs" "$T/exports" "$T/exports_20k" "$T/exports_w246" \
    "$T/exports_w233"
cp "$S/adni_width_cluster.py" "$T/stage90/adni_width.py"
[ "$(sha256sum "$T/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "not the cluster's adni_width.py"; exit 1; }
"$PY" - "$D/bank_causal_nofield_fixedpos" "$T" <<'EOF'
import sys
import numpy as np
source, t = sys.argv[1:3]
for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
    train = np.asarray(np.load(f"{source}/train_{key}.npy", mmap_mode="r")[:64])
    val = np.asarray(np.load(f"{source}/val_{key}.npy", mmap_mode="r")[:32])
    np.save(f"{t}/main/train_{key}.npy", train[:40])
    np.save(f"{t}/extra/train_{key}.npy", train[40:])
    np.save(f"{t}/main/val_{key}.npy", val)
    np.save(f"{t}/main/test_{key}.npy", val)
for split, n in (("train", 40), ("val", 32), ("test", 32)):
    np.save(f"{t}/main/{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))
print("main 40 + extra 24 training rows, 32 validation and test rows")
EOF
P246=$D/causal/stage246:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
P233=$D/causal/stage233:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
COMMON=(--pool tail --t1key t1_04 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints --device cpu)
B=adni_n4_96_codebatch_predict1_c20_50k_j3_amigo_s42
W=adni_n4_96_codebatch_predict1_c20_20k_j3_whole_s42
PYTHONPATH=$P246 "$PY" "$D/causal/stage246/warm.py" "$T/main" "$T/runs/$B" cold 4 2 "${COMMON[@]}" \
    --extra-bank "$T/extra" --seed 42 > "$T/$B.log" 2>&1
PYTHONPATH=$P246 "$PY" "$D/causal/stage246/warm.py" "$T/main" "$T/runs/$W" cold 4 2 "${COMMON[@]}" --seed 42 \
    > "$T/$W.log" 2>&1
for r in $B $W; do grep -qE '^(TEST|DONE)' "$T/$r.log" || { echo "$r did not finish training"; tail "$T/$r.log"; exit 1; }; done
grep -h '^extra bank' "$T/$B.log"
# B: final and mid-run exports, as job_train246.sh makes them
PYTHONPATH=$P246 "$PY" "$D/causal/stage246/export246.py" "$T/exports" "$T/runs/$B" > "$T/export_B.log" 2>&1
K=$T/runs/${B}_step20k
mkdir -p "$K"
cp "$T/runs/$B/report.json" "$K/report.json"
cp "$T/runs/$B/model_00002.pt" "$K/model.pt"
PYTHONPATH=$P246 "$PY" "$D/causal/stage246/export246.py" "$T/exports_20k" "$K" > "$T/export20k_B.log" 2>&1
# B's report without the extra bank: the bank's split alone for the gauge
G=$T/runs/${B}_bankgauge
mkdir -p "$G"
cp "$T/runs/$B/model.pt" "$G/model.pt"
"$PY" - "$T/runs/$B/report.json" "$G/report.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
r.pop("extra_bank")
r["args"]["extra_bank"] = "None"
json.dump(r, open(sys.argv[2], "w"))
EOF
PYTHONPATH=$P246 "$PY" "$D/causal/stage246/export246.py" "$T/exports" "$G" > "$T/export_Bbank.log" 2>&1
# without the option: export246.py and export233.py on the same run
PYTHONPATH=$P246 "$PY" "$D/causal/stage246/export246.py" "$T/exports_w246" "$T/runs/$W" > "$T/export_W246.log" 2>&1
PYTHONPATH=$P233 "$PY" "$D/causal/stage233/export233.py" "$T/exports_w233" "$T/runs/$W" > "$T/export_W233.log" 2>&1
for f in "$T/exports/$B.npz" "$T/exports_20k/${B}_step20k.npz" "$T/exports/${B}_bankgauge.npz" \
    "$T/exports_w246/$W.npz" "$T/exports_w233/$W.npz"; do
    test -f "$f" || { echo "missing export: $f"; tail -n 20 "$T"/export*.log; exit 1; }
done
LINE='^gauge recomputed over all 64 training rows (40 of the bank, 24 extra; the bank.s split alone has 40)'
echo "gauge lines:"
for l in export_B export20k_B export_Bbank export_W246 export_W233; do
    echo "  $l: $(grep -c "$LINE" "$T/$l.log") all-rows gauge line(s)"
done
[ "$(grep -c "$LINE" "$T/export_B.log")" = 1 ]
[ "$(grep -c "$LINE" "$T/export20k_B.log")" = 1 ]
! grep -q '^gauge recomputed' "$T/export_Bbank.log" "$T/export_W246.log" "$T/export_W233.log"
"$PY" - "$T" "$B" "$W" <<'EOF'
import json, sys
import numpy as np
t, b, w = sys.argv[1:4]
z = {"B": f"{t}/exports/{b}.npz", "B20": f"{t}/exports_20k/{b}_step20k.npz", "Bbank": f"{t}/exports/{b}_bankgauge.npz",
     "W246": f"{t}/exports_w246/{w}.npz", "W233": f"{t}/exports_w233/{w}.npz"}
z = {k: np.load(v) for k, v in z.items()}
ids = {s: np.load(f"{t}/main/{s}_ids.npy") for s in ("train", "val", "test")}
for name, e in z.items():
    meta = json.loads(str(e["meta"]))
    shapes = {k: e[k].shape for k in e.files if k.startswith("code")}
    finite = all(np.isfinite(e[k]).all() for k in e.files if k.startswith("code"))
    same_ids = all(np.array_equal(e[f"ids_{s}"], ids[s]) for s in ids)
    assert finite and same_ids and shapes == {"code_train": (2, 40, 20), "code_val": (2, 32, 20),
                                              "code_test": (2, 32, 20)}, (name, shapes, finite, same_ids)
    print(name, "step", meta["step"], "run", meta["run"], shapes, "finite", finite, "the main bank's subjects", same_ids)
codes = [k for k in z["B"].files if k.startswith("code")]
gap = lambda a, c: max(float(np.abs(z[a][k] - z[c][k]).max()) for k in codes)
print("B final and mid-run codes differ by", gap("B", "B20"))
print("B with all rows' gauge and with the bank's split alone differ by", gap("B", "Bbank"))
print("the run without the option exported by export246.py and by export233.py differ by", gap("W246", "W233"))
assert json.loads(str(z["B"]["meta"]))["step"] == 4 and json.loads(str(z["B20"]["meta"]))["step"] == 2
assert gap("B", "B20") > 0 and gap("B", "Bbank") > 0 and gap("W246", "W233") == 0
EOF
# --extra-codes, as the job runs it for B's step-20,000 folder and for CV (here W, a run without the option): codes of
# every extra row and of the bank's training rows, the latter equal to the run's own export (the same gauge)
PYTHONPATH=$P246 "$PY" "$D/causal/stage246/export246.py" --extra-codes "$T/extra_codes/${B}_step20k.npz" "$K" \
    "$T/extra" > "$T/extra_B20.log" 2>&1
PYTHONPATH=$P246 "$PY" "$D/causal/stage246/export246.py" --extra-codes "$T/extra_codes/$W.npz" "$T/runs/$W" \
    "$T/extra" > "$T/extra_W.log" 2>&1
grep -h '^EXTRA CODES' "$T/extra_B20.log" "$T/extra_W.log"
"$PY" - "$T" "$B" "$W" <<'EOF'
import json, sys
import numpy as np
t, b, w = sys.argv[1:4]
for name, codes, export, rows in ((f"{b}_step20k", f"{t}/extra_codes/{b}_step20k.npz", f"{t}/exports_20k/{b}_step20k.npz", 64),
                                  (w, f"{t}/extra_codes/{w}.npz", f"{t}/exports_w246/{w}.npz", 40)):
    c, e = np.load(codes), np.load(export)
    meta = json.loads(str(c["meta"]))
    gap = float(np.abs(c["code_adni_train"] - e["code_train"]).max())
    print(name, "extra", c["code_extra"].shape, "gauge rows", meta["gauge_rows"], "step", meta["step"],
          "training codes against its export: largest difference", gap)
    assert c["code_extra"].shape == (2, 24, 20) and np.isfinite(c["code_extra"]).all()
    assert meta["gauge_rows"] == rows and meta["extra_rows"] == 24 and len(meta["extra_sha256"]) == 64 and gap == 0
EOF
echo "EXPORT PATH PASSES"
