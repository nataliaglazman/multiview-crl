#!/bin/bash
# Stage 265: job_train265.sh's export steps end to end on the synthetic stand-in bank (no ADNI data), every arm, with
# the cluster's adni_width.py (04369a9e05ec) on the path. Each arm trains 50 steps (evaluations at 0, 25 and 50,
# --keep-checkpoints) with the job's flags (cut from job_train265.sh); the run is exported with export265.py; the
# mid-run folder is built as the job builds it (report.json + model_00025.pt as model.pt) and exported; a tail arm's
# TailCode share is computed with tailshare265.py. Last, finals lines are built from the real logs with finals265.sh
# (as job_s265_score.sh builds them) and read with score265.finals_of and gate_k. The stand-in's 4^3 map has no cell at
# occupancy .9, so training, export and tail share run through wrappers that set ae_interior_cells' occupancy to .8
# (ADNI's 6^3 map has 23 cells at .9; the copy check runs the same way). Writes check_export265.txt beside this file.
#   bash out/burden_feasibility_20261102/causal/stage265/check_export265.sh
set -euo pipefail
W=/tmp/claude-9972/-home-ng24-projects-multiview-crl/7b0f047e-6974-48d5-a81d-34510ebf68e8/scratchpad/s265
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
S=$D/causal/stage265
PY=$HOME/miniconda3/envs/monai_env/bin/python
T=$W/exporttest
OUT=$S/check_export265.txt
rm -rf "$T"
mkdir -p "$T/bank" "$T/stage90" "$T/runs" "$T/exports" "$T/exports_10k" "$T/tailshare" "$T/logs"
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
for kind in train export tailshare; do
    case "$kind" in
        train) target="import warm as m" ;;
        export) target="import export265 as m" ;;
        tailshare) target="import tailshare265 as m" ;;
    esac
    cat > "$T/standin_$kind.py" <<EOF
import sys
sys.path.insert(0, "$S")
import warm
assert warm.__file__ == "$S/warm.py", warm.__file__
warm.ae_interior_cells.__defaults__ = (0.8,)  # the stand-in's occupancy (its 4^3 map has no cell at .9)
$target
sys.argv = [m.__file__] + sys.argv[1:]
m.main()
EOF
done
export PYTHONPATH=$S:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=  # on the CPU
{
    for f in job_train265.sh warm.py export265.py tailshare265.py finals265.sh score265.py job_s265_score.sh; do
        echo "$f $(sha256sum "$S/$f" | cut -c1-12)"
    done
    echo "adni_width (cluster) 04369a9e05ec"
} > "$OUT"
# The job's flags, cut from job_train265.sh.
COMMON=($(sed -n '/^COMMON=(/,/)$/p' "$S/job_train265.sh" | tr -d '()' | sed 's/^COMMON=//'))
[ "${#COMMON[@]}" -gt 20 ] || { echo "could not cut COMMON"; exit 1; }
for i in "${!COMMON[@]}"; do [ "${COMMON[$i]}" = t1 ] && [ "${COMMON[$((i - 1))]}" = --t1key ] && COMMON[$i]=t1_04; done
echo "flags: ${COMMON[*]}" | tee -a "$OUT"
declare -A RUNS
for ARM in T Tr P TP; do
    line=$(grep -E "^    $ARM\) EXTRA=" "$S/job_train265.sh")
    EXTRA=($(sed -E 's/^.*EXTRA=\(([^)]*)\).*$/\1/' <<< "$line"))
    RUN=$(sed -E 's/^.*RUN=([^ ;]*)_s\$SEED.*$/\1/' <<< "$line")_s42
    RUNS[$ARM]=$RUN
    echo "$ARM: ${EXTRA[*]} -> $RUN" | tee -a "$OUT"
    echo "gpu (stand-in) cpu" > "$T/logs/stage265_${ARM}_s42.log"
    echo "stage265/warm.py (stand-in) cold 50 25 ${COMMON[*]} ${EXTRA[*]} --seed 42" > "$T/logs/$RUN.log"
    "$PY" "$T/standin_train.py" "$T/bank" "$T/runs/$RUN" cold 50 25 "${COMMON[@]}" "${EXTRA[@]}" --seed 42 \
        --device cpu >> "$T/logs/$RUN.log" 2>&1
    grep -qE '^(TEST|DONE)' "$T/logs/$RUN.log" || { echo "$RUN did not finish training"; tail "$T/logs/$RUN.log"; exit 1; }
    "$PY" "$T/standin_export.py" "$T/exports" "$T/runs/$RUN" > "$T/logs/export_$ARM.log" 2>&1
    test -f "$T/exports/$RUN.npz" || { echo "missing export: $RUN.npz"; cat "$T/logs/export_$ARM.log"; exit 1; }
    K=$T/runs/${RUN}_step10k
    mkdir -p "$K"
    cp "$T/runs/$RUN/report.json" "$K/report.json"
    cp "$T/runs/$RUN/model_00025.pt" "$K/model.pt"
    "$PY" "$T/standin_export.py" "$T/exports_10k" "$K" > "$T/logs/export10k_$ARM.log" 2>&1
    test -f "$T/exports_10k/${RUN}_step10k.npz" || { echo "missing export: ${RUN}_step10k.npz"; exit 1; }
    case "$ARM" in
        T|Tr|TP) "$PY" "$T/standin_tailshare.py" "$T/tailshare/tailshare_$RUN.json" "$T/runs/$RUN" "$T/bank" \
            > "$T/logs/tailshare_$ARM.log" 2>&1 || { echo "tail share failed"; cat "$T/logs/tailshare_$ARM.log"; exit 1; } ;;
    esac
done
: > "$T/finals.txt"
for ARM in T Tr P TP; do
    bash "$S/finals265.sh" "${RUNS[$ARM]}" "$T/logs/${RUNS[$ARM]}.log" "$T/logs/stage265_${ARM}_s42.log" "0|25|50" \
        >> "$T/finals.txt"
done
cp "$T/finals.txt" "$S/check_export265_finals.txt"
"$PY" - "$T" "$S" <<'EOF' | tee -a "$OUT"
import json
import sys
from pathlib import Path

import numpy as np

T, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(S))
import warm

warm.ae_interior_cells.__defaults__ = (0.8,)
import export265
import score265

ok = True
loaded = []
codes = {}
banks = None
for arm in score265.ARMS:
    run = score265.RUN_NAME[arm].format(42)
    for folder, name in (("exports", run), ("exports_10k", f"{run}_step10k")):
        f = T / folder / f"{name}.npz"
        d = np.load(f)
        shapes = {k: d[k].shape for k in ("code_train", "code_val", "code_test")}
        good = all(s[0] == 2 and s[2] == 512 for s in shapes.values()) and all(
            np.isfinite(d[k]).all() for k in shapes) and len(d["ids_train"]) == shapes["code_train"][1]
        ok &= good
        codes[(arm, folder)] = d["code_val"]
        print(f"{folder}/{f.name}: {shapes} finite and 512 wide {good}")
    # the export holds the code the reloaded run gives, gauged over the clean training images as adni_width does
    report, model, pool, residual, step = export265.load(T / "runs" / run, "cpu")
    if banks is None:
        banks = {s: warm.Bank(str(T / "bank"), s, "t1_04", None, residual, real=True) for s in ("train", "val")}
    fresh = warm.recalibrated_pool(model, pool, banks["train"], "cpu")
    direct = np.stack(warm.features(model, banks["val"], "cpu", pool=fresh)["code"]).astype(np.float32)
    same = bool(np.allclose(codes[(arm, "exports")], direct, rtol=1e-5, atol=1e-6))
    differs = float(np.abs(codes[(arm, "exports")] - codes[(arm, "exports_10k")]).max())
    ok &= same and differs > 0 and step == 50
    print(f"{arm}: the export equals the reloaded run's recalibrated code {same}; step 25 differs by {differs:.3g}; "
          f"step {step}; pool {type(pool).__name__}, gauge {type(pool.gauges[0]).__name__}")
    loaded.append(f"{arm}_s42")
arms_differ = all(np.abs(codes[(x, "exports")] - codes[(y, "exports")]).max() > 0
                  for i, x in enumerate(score265.ARMS) for y in score265.ARMS[i + 1:])
ok &= arms_differ
print(f"the four arms' exports differ from one another {arms_differ}")
for arm in ("T", "Tr", "TP"):
    rec = json.loads((T / "tailshare" / f"tailshare_{score265.RUN_NAME[arm].format(42)}.json").read_text())
    good = all(np.isfinite(rec[v]["branch_share"]) and rec[v]["branch_share"] > 0 and rec[v]["subjects"] == 64
               for v in ("T1", "FLAIR"))
    ok &= good
    print(f"tail share {arm}: T1 {rec['T1']['branch_share']:.4f}, FLAIR {rec['FLAIR']['branch_share']:.4f} over "
          f"{rec['T1']['subjects']} new subjects; finite and above 0 (the branch starts at zero) {good}")
finals = score265.finals_of((T / "finals.txt").read_text())
parsed = True
for arm in score265.ARMS:
    rec = finals[score265.RUN_NAME[arm].format(42)]
    terms = {"global", "predict"} if arm in ("P", "TP") else {"global"}
    parsed &= (sorted(k for k in rec if isinstance(k, int)) == [0, 25, 50] and rec[0].get("top1_new") is not None
               and rec[50].get("train", {}).keys() == terms and rec.get("gpu") == "(stand-in) cpu")
    parsed &= (rec.get("predict") == (1, 1)) if arm in ("P", "TP") else "predict" not in rec
score265.LAST = 50  # gate K's prediction count at this run length: one 50-step line
gk = score265.gate_k(finals, loaded)
parsed &= all(all(v.values()) for v in gk.values())
ok &= parsed
print(f"finals from the real logs: steps [0, 25, 50] with the arms' terms, prediction counts and gate K {gk}; parsed "
      f"{parsed}")
print("EXPORT PATH", "PASSES" if ok else "FAILS")
EOF
grep -q "^EXPORT PATH PASSES" "$OUT"
