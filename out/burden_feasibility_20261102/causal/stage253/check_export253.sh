#!/bin/bash
# Stage 253: run job_train253.sh's steps after training end to end on a stand-in bank (no ADNI data), CPU only.
# adni_width.py is the cluster's copy (04369a9e05ec), first on the path. Stage 233's check_export.sh and stage 246's
# check_export246.sh, adapted.
#  - G: train 4 steps on a stand-in bank (64 training rows, 32 validation and test rows; checkpoints at 2 and 4) with
#    --rebuild-gauge recomputed; count its rebuild-gauge lines over the 64 rows as the job counts them over 1,121 (one
#    rebuild, at step 1); export it with export253.py and check the export as the job does. G's log, cut and labelled as
#    job_s253_score.sh does, parses through score253.finals_of (gate R's line, over the 64 rows).
#  - Without the option: a run of this copy exported by export253.py and by stage 220's export220.py (each with its own
#    warm.py first on the path, as the jobs run them) gives the same codes, and so does a run of stage 220's copy
#    exported by export220.py (CV's path). G's codes differ from them.
#   bash causal/stage253/check_export253.sh > causal/stage253/check_export.txt 2>&1
set -euo pipefail
S=/tmp/claude-9972/-home-ng24-projects-multiview-crl/c9201e90-ba90-4bb5-830c-dea380dbbbce/scratchpad/s253
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
PY=$HOME/miniconda3/envs/monai_env/bin/python
T=$S/exporttest253
rm -rf "$T"; mkdir -p "$T/bank" "$T/stage90" "$T/runs" "$T/exports" "$T/exports_w253" "$T/exports_w220" "$T/exports_v220"
cp "$S/adni_width_cluster.py" "$T/stage90/adni_width.py"
[ "$(sha256sum "$T/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "not the cluster's adni_width.py"; exit 1; }
"$PY" - "$D/bank_causal_nofield_fixedpos" "$T/bank" <<'EOF'
import sys
import numpy as np
source, bank = sys.argv[1:3]
for key in ("t1_04", "flair", "t1_04_res", "flair_res"):
    train = np.asarray(np.load(f"{source}/train_{key}.npy", mmap_mode="r")[:64])
    val = np.asarray(np.load(f"{source}/val_{key}.npy", mmap_mode="r")[:32])
    np.save(f"{bank}/train_{key}.npy", train)
    np.save(f"{bank}/val_{key}.npy", val)
    np.save(f"{bank}/test_{key}.npy", val)
for split, n in (("train", 64), ("val", 32), ("test", 32)):
    np.save(f"{bank}/{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))
print("stand-in bank: 64 training rows, 32 validation and test rows")
EOF
P253=$D/causal/stage253:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
P220=$D/causal/stage220:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
COMMON=(--pool tail --t1key t1_04 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints --device cpu)
G=adni_n4_96_codebatch_predict1_c20_20k_j3_regauge_s42
W=adni_n4_96_codebatch_predict1_c20_20k_j3_stored_s42
V=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s42
PYTHONPATH=$P253 "$PY" "$D/causal/stage253/warm.py" "$T/bank" "$T/runs/$G" cold 4 2 "${COMMON[@]}" \
    --rebuild-gauge recomputed --seed 42 > "$T/$G.log" 2>&1
PYTHONPATH=$P253 "$PY" "$D/causal/stage253/warm.py" "$T/bank" "$T/runs/$W" cold 4 2 "${COMMON[@]}" --seed 42 \
    > "$T/$W.log" 2>&1
PYTHONPATH=$P220 "$PY" "$D/causal/stage220/warm.py" "$T/bank" "$T/runs/$V" cold 4 2 "${COMMON[@]}" --seed 42 \
    > "$T/$V.log" 2>&1
for r in $G $W $V; do
    grep -qE '^(TEST|DONE)' "$T/$r.log" || { echo "$r did not finish training"; tail "$T/$r.log"; exit 1; }
    [ -f "$T/runs/$r/model.pt" ] && [ -f "$T/runs/$r/model_00004.pt" ] && [ -f "$T/runs/$r/report.json" ] \
        || { echo "$r: model.pt, model_00004.pt or report.json is missing"; exit 1; }
done
# the job's gate-R count, over the stand-in's 64 training rows
n=$(grep -cE "^step +[0-9]+ rebuild gauge recomputed over 64 training subjects; " "$T/$G.log" || true)
echo "rebuild-gauge lines over the 64 training rows: G $n, without the option $(grep -c 'rebuild gauge' "$T/$W.log" || true)"
grep -E '^step +[0-9]+ (rebuild gauge|code neighbourhoods)' "$T/$G.log" | cut -c1-200
[ "$n" = 1 ]
if grep -q 'rebuild gauge' "$T/$W.log" "$T/$V.log"; then echo "a run without the option logged a rebuild-gauge line"; exit 1; fi
for r in $G $W $V; do [ "$(grep -cE '^step +[0-9]+ code neighbourhoods rebuilt' "$T/$r.log")" = 1 ]; done
# the exports, as job_train253.sh makes G's and stage 220's job made CV's
PYTHONPATH=$P253 "$PY" "$D/causal/stage253/export253.py" "$T/exports" "$T/runs/$G" > "$T/export_G.log" 2>&1
PYTHONPATH=$P253 "$PY" "$D/causal/stage253/export253.py" "$T/exports_w253" "$T/runs/$W" > "$T/export_W253.log" 2>&1
PYTHONPATH=$P220 "$PY" "$D/causal/stage220/export220.py" "$T/exports_w220" "$T/runs/$W" > "$T/export_W220.log" 2>&1
PYTHONPATH=$P220 "$PY" "$D/causal/stage220/export220.py" "$T/exports_v220" "$T/runs/$V" > "$T/export_V220.log" 2>&1
for f in "$T/exports/$G.npz" "$T/exports_w253/$W.npz" "$T/exports_w220/$W.npz" "$T/exports_v220/$V.npz"; do
    test -f "$f" || { echo "missing export: $f"; tail -n 20 "$T"/export*.log; exit 1; }
done
# job_train253.sh's check of its export, with the stand-in's 64 rows for the bank's 1,121
"$PY" -c "import numpy as np
d = np.load('$T/exports/$G.npz')
assert d['code_train'].shape == (2, 64, 20), d['code_train'].shape
assert 'gauge_recomputed_mean' in d.files and np.isfinite(d['code_train']).all()
print('export: codes for', d['code_train'].shape[1], 'training subjects; gauge recomputed')"
# job_s253_score.sh's lines from G's log, through score253.finals_of
{ grep -E '^step +(50|20000) |^step +[0-9]+ rebuild gauge recomputed ' "$T/$G.log" | grep -v 'neighbourhoods rebuilt' \
    || true; } | cut -c1-400 | sed "s/^/$G: /" > "$T/finals.txt"
# -P: `python -` would put the working folder first, whose older recon_check.py shadows stage 253's copy
PYTHONPATH=$P253:$D/causal/stage187 "$PY" -P - "$T/finals.txt" "$G" <<'EOF'  # score253 needs stage 187, as in job_s253_score.sh
import math, sys
import score253, core246, recon_check
for m in (score253, core246, recon_check):
    assert m.__file__.endswith("/stage253/" + m.__name__ + ".py"), m.__file__
rec = score253.finals_of(open(sys.argv[1]).read())[sys.argv[2]]
rb = rec["rebuilds"]
print("finals: rebuild-gauge lines parsed at steps", sorted(rb), "over", sorted({r["n"] for r in rb.values()}),
      "rows; T1", rb[1]["T1"], "FLAIR", rb[1]["FLAIR"])
assert sorted(rb) == [1] and rb[1]["n"] == 64
assert all(math.isfinite(x) and x >= 0 for r in rb.values() for v in ("T1", "FLAIR") for x in r[v].values())
EOF
"$PY" - "$T" "$G" "$W" "$V" <<'EOF'
import json, sys
import numpy as np
t, g, w, v = sys.argv[1:5]
z = {"G": f"{t}/exports/{g}.npz", "W253": f"{t}/exports_w253/{w}.npz", "W220": f"{t}/exports_w220/{w}.npz",
     "V220": f"{t}/exports_v220/{v}.npz"}
z = {k: np.load(p) for k, p in z.items()}
ids = {s: np.load(f"{t}/bank/{s}_ids.npy") for s in ("train", "val", "test")}
for name, e in z.items():
    meta = json.loads(str(e["meta"]))
    shapes = {k: e[k].shape for k in e.files if k.startswith("code")}
    finite = all(np.isfinite(e[k]).all() for k in e.files if k.startswith("code"))
    same_ids = all(np.array_equal(e[f"ids_{s}"], ids[s]) for s in ids)
    assert finite and same_ids and shapes == {"code_train": (2, 64, 20), "code_val": (2, 32, 20),
                                              "code_test": (2, 32, 20)}, (name, shapes, finite, same_ids)
    assert meta["step"] == 4 and meta["gauge"] == "recomputed" and "gauge_recomputed_mean" in e.files, (name, meta)
    print(name, "step", meta["step"], "run", meta["run"], shapes, "finite", finite, "the bank's subjects", same_ids)
codes = [k for k in z["G"].files if k.startswith("code")]
gap = lambda a, b: max(float(np.abs(z[a][k] - z[b][k]).max()) for k in codes)
print("the run without the option exported by export253.py and by export220.py differ by", gap("W253", "W220"))
print("it and stage 220's copy's run (export220.py) differ by", gap("W253", "V220"))
print("G and the run without the option differ by", gap("G", "W253"))
assert gap("W253", "W220") == 0 and gap("W253", "V220") == 0 and gap("G", "W253") > 0
EOF
echo "EXPORT PATH PASSES"
