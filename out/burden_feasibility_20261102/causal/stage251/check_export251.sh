#!/bin/bash
# Stage 251: job_train.sh's export steps end to end on a stand-in bank (no ADNI data), both arms, with the cluster's
# adni_width.py (04369a9e05ec) first on the path. Each arm trains 50 steps (evaluations at 0, 25 and 50,
# --keep-checkpoints) with the job's flags (cut from job_train.sh); the run is exported with export228.py; the mid-run
# folder is built as the job builds it (report.json + model_00025.pt as model.pt) and exported; for P512 the best held-out
# checkpoint is picked with the job's own snippet (cut from job_train.sh) and exported; for E512 the untrained twin is
# exported with the job's commands and export_twin251.py, and its codes are checked against the untrained encoders
# (warm.load_ae_run) and P512's start. Last, finals lines are built from the real logs as job_s251_score.sh builds them
# and read with score251.finals_of. Writes check_export251.txt beside this file.
#   bash out/burden_feasibility_20261102/causal/stage251/check_export251.sh
set -euo pipefail
W=/tmp/claude-9972/-home-ng24-projects-multiview-crl/e6cb032b-cd0c-42c1-85d8-f3a45cbc4f48/scratchpad/s251
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
S=$D/causal/stage251
PY=$HOME/miniconda3/envs/monai_env/bin/python
T=$W/exporttest
OUT=$S/check_export251.txt
rm -rf "$T"
mkdir -p "$T/bank" "$T/stage90" "$T/runs" "$T/exports" "$T/exports_10k" "$T/exports_best" "$T/exports_untrained" "$T/logs"
cp "$W/adni_width_cluster.py" "$T/stage90/adni_width.py"
[ "$(sha256sum "$T/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "not the cluster's adni_width.py"; exit 1; }
for f in "$W"/bank/*.npy; do ln -s "$f" "$T/bank/$(basename "$f")"; done
for key in t1_04 flair t1_04_res flair_res; do ln -s "$W/bank/val_$key.npy" "$T/bank/test_$key.npy"; done
"$PY" - "$T/bank" <<'EOF'
import sys
import numpy as np
bank = sys.argv[1]
for split in ("train", "val", "test"):
    n = np.load(f"{bank}/{split}_t1_04.npy", mmap_mode="r").shape[0]
    np.save(f"{bank}/{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))
EOF
export PYTHONPATH=$D/causal/stage228:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=  # the exports on the CPU
{
    echo "job_train.sh $(sha256sum "$S/job_train.sh" | cut -c1-12)"
    echo "export_twin251.py $(sha256sum "$S/export_twin251.py" | cut -c1-12)"
    echo "score251.py $(sha256sum "$S/score251.py" | cut -c1-12)"
    echo "job_s251_score.sh $(sha256sum "$S/job_s251_score.sh" | cut -c1-12)"
    echo "warm $(sha256sum "$D/causal/stage228/warm.py" | cut -c1-12) export228 $(sha256sum "$D/causal/stage228/export228.py" | cut -c1-12) adni_width (cluster) 04369a9e05ec"
} > "$OUT"
# The job's flags and its best-checkpoint snippet, cut from job_train.sh.
COMMON=($(sed -n '/^COMMON=(/,/)$/p' "$S/job_train.sh" | tr -d '()' | sed 's/^COMMON=//'))
[ "${#COMMON[@]}" -gt 20 ] || { echo "could not cut COMMON"; exit 1; }
for i in "${!COMMON[@]}"; do [ "${COMMON[$i]}" = t1 ] && [ "${COMMON[$((i - 1))]}" = --t1key ] && COMMON[$i]=t1_04; done
echo "flags: ${COMMON[*]}" | tee -a "$OUT"
sed -n '/^    BEST=\$(python/,/^)$/p' "$S/job_train.sh" | sed '1s/.*/"$PY" - "$1" <<'"'"'EOF'"'"'/;$d' > "$T/best.sh"
grep -q 'heldout_recon' "$T/best.sh" || { echo "could not cut the best-checkpoint snippet"; exit 1; }
for ARM in E P; do
    case "$ARM" in E) EXTRA=(); TAG=aeenc ;; P) EXTRA=(--recon-only); TAG=aerecon ;; esac
    RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_${TAG}_s42
    "$PY" "$D/causal/stage228/warm.py" "$T/bank" "$T/runs/$RUN" cold 50 25 "${COMMON[@]}" "${EXTRA[@]}" --seed 42 \
        --device cpu > "$T/logs/$RUN.log" 2>&1
    grep -qE '^(TEST|DONE)' "$T/logs/$RUN.log" || { echo "$RUN did not finish training"; tail "$T/logs/$RUN.log"; exit 1; }
    "$PY" "$D/causal/stage228/export228.py" "$T/exports" "$T/runs/$RUN" > "$T/logs/export_$ARM.log" 2>&1
    test -f "$T/exports/$RUN.npz" || { echo "missing export: $RUN.npz"; cat "$T/logs/export_$ARM.log"; exit 1; }
    K=$T/runs/${RUN}_step10k
    mkdir -p "$K"
    cp "$T/runs/$RUN/report.json" "$K/report.json"
    cp "$T/runs/$RUN/model_00025.pt" "$K/model.pt"
    "$PY" "$D/causal/stage228/export228.py" "$T/exports_10k" "$K" > "$T/logs/export10k_$ARM.log" 2>&1
    test -f "$T/exports_10k/${RUN}_step10k.npz" || { echo "missing export: ${RUN}_step10k.npz"; exit 1; }
    if [ "$ARM" = P ]; then
        # the job's snippet reads steps >= 2000, so here the report's steps are scaled by 1000
        "$PY" - "$T/runs/$RUN/report.json" "$T/scaled.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
for row in r["history"]:
    row["step"] *= 1000
json.dump(r, open(sys.argv[2], "w"))
EOF
        BEST=$(PY=$PY bash "$T/best.sh" "$T/scaled.json")
        BEST=$((BEST / 1000))
        B=$T/runs/${RUN}_best
        mkdir -p "$B"
        cp "$T/runs/$RUN/report.json" "$B/report.json"
        if [ "$BEST" = 50 ]; then cp "$T/runs/$RUN/model.pt" "$B/model.pt"; else cp "$T/runs/$RUN/model_$(printf %05d "$BEST").pt" "$B/model.pt"; fi
        echo "best held-out reconstruction at step $BEST" > "$T/logs/best_${ARM}_s42.txt"
        "$PY" "$D/causal/stage228/export228.py" "$T/exports_best" "$B" > "$T/logs/exportbest_$ARM.log" 2>&1
        test -f "$T/exports_best/${RUN}_best.npz" || { echo "missing export: ${RUN}_best.npz"; exit 1; }
        echo "P512: best held-out checkpoint at step $BEST of 25, 50" | tee -a "$OUT"
    else
        U=$T/runs/${RUN}_untrained
        mkdir -p "$U"
        cp "$T/runs/$RUN/report.json" "$U/report.json"
        rm -f "$T/exports_untrained/${RUN}_untrained.npz"
        "$PY" "$S/export_twin251.py" "$T/exports_untrained" "$U" > "$T/logs/exportuntrained_s42.log" 2>&1
        test -f "$T/exports_untrained/${RUN}_untrained.npz" || { echo "missing export: ${RUN}_untrained.npz"; cat "$T/logs/exportuntrained_s42.log"; exit 1; }
    fi
done
# finals lines from the real logs, as job_s251_score.sh builds them (steps 0, 25 and 50 here), then score251.finals_of
: > "$T/finals.txt"
for ARM in E P; do
    case "$ARM" in E) TAG=aeenc ;; P) TAG=aerecon ;; esac
    run=adni_n4_96_codebatch_predict0_c512_20k_j3_${TAG}_s42
    echo "gpu (stand-in) cpu" | cut -c1-120 | sed "s/^/$run: /" >> "$T/finals.txt"
    { grep -E '^step +(0|25|50) ' "$T/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-200 | sed "s/^/$run: /" >> "$T/finals.txt"
    if [ -f "$T/logs/best_${ARM}_s42.txt" ]; then sed "s/^/$run: /" "$T/logs/best_${ARM}_s42.txt" >> "$T/finals.txt"; fi
done
"$PY" - "$T" "$S" <<'EOF' | tee -a "$OUT"
import sys
from pathlib import Path

import numpy as np
import torch

T, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(S))
import export228
import score251
import warm

ok = True
E = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s42"
P = "adni_n4_96_codebatch_predict0_c512_20k_j3_aerecon_s42"
files = [T / "exports" / f"{E}.npz", T / "exports" / f"{P}.npz", T / "exports_10k" / f"{E}_step10k.npz",
         T / "exports_10k" / f"{P}_step10k.npz", T / "exports_best" / f"{P}_best.npz",
         T / "exports_untrained" / f"{E}_untrained.npz"]
for f in files:
    d = np.load(f)
    shapes = {k: d[k].shape for k in ("code_train", "code_val", "code_test")}
    good = all(s[0] == 2 and s[2] == 512 for s in shapes.values()) and all(
        np.isfinite(d[k]).all() for k in shapes) and len(d["ids_train"]) == shapes["code_train"][1]
    ok &= good
    print(f"{f.parent.name}/{f.name}: {shapes} finite and 512 wide {good}")
twin = np.load(T / "exports_untrained" / f"{E}_untrained.npz")
trained = np.load(T / "exports" / f"{E}.npz")
report, model, pool, residual, step = export228.load(T / "runs" / E, "cpu", trained=False)
banks = {s: warm.Bank(str(T / "bank"), s, "t1_04", None, residual, real=True) for s in ("train", "val")}
pool = warm.recalibrated_pool(model, pool, banks["train"], "cpu")  # as adni_width.export does
direct = np.stack(warm.features(model, banks["val"], "cpu", pool=pool)["code"]).astype(np.float32)
_, p_model, p_pool, _, _ = export228.load(T / "runs" / P, "cpu", trained=False)
p_pool = warm.recalibrated_pool(p_model, p_pool, banks["train"], "cpu")
p_direct = np.stack(warm.features(p_model, banks["val"], "cpu", pool=p_pool)["code"]).astype(np.float32)
same = bool(np.allclose(twin["code_val"], direct, rtol=0, atol=1e-6))
start = bool(np.array_equal(direct, p_direct))
moved = float(np.abs(trained["code_val"] - twin["code_val"]).max())
ok &= same and start and moved > 0 and step == 0
print(f"untrained twin: equals the untrained encoders' codes {same}; equals P512's untrained codes {start}; differs "
      f"from E512's trained export by up to {moved:.3g}; step {step}")
finals = score251.finals_of((T / "finals.txt").read_text())
e, p = finals[E], finals[P]
parsed = (e.get(0, {}).get("top1_new") is not None and e.get(50, {}).get("train", {}).keys() == {"global"}
          and p.get(0, {}).get("recon") is not None and p.get(50, {}).get("recon") is not None
          and p.get(50, {}).get("train", {}).keys() == {"global", "recon"} and p.get("best_step") in (25, 50)
          and e.get("gpu") == "(stand-in) cpu")
ok &= parsed
print(f"finals from the real logs: E512 steps {sorted(k for k in e if isinstance(k, int))}, step 50 terms "
      f"{e.get(50, {}).get('train')}; P512 steps {sorted(k for k in p if isinstance(k, int))}, step 50 terms "
      f"{p.get(50, {}).get('train')}, best step {p.get('best_step')}; parsed {parsed}")
print("EXPORT PATH", "PASSES" if ok else "FAILS")
EOF
grep -q "^EXPORT PATH PASSES" "$OUT"
