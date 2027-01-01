#!/bin/bash
# Stage 405: the training job script itself (both arms) and the reading job's join, on made-up scans (stage 313's check: 32^3 voxels, on the processor), in a folder laid out like the cluster's checkout.
#   bash trial405.sh WORK        Stand-ins for R1 and P1 are trained first with the same copy and no --fine-last. Six steps each; nothing here says anything about real scans.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PATH=$(dirname $PY):$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=""
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R"/{stage405,stage90,adni/runs,adni/stage330/joined} "$M/out/regional_pilot_20261028"
cp "$C"/stage405/{RULES.md,warm.py,export405.py,read405.py,job_train405.sh} "$R/stage405/"
cp $D/*.py "$R/"; mv "$R/adni_width.py" "$R/stage90/adni_width.py"; cp -r $D/reference "$R/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -sfn "$ROOT/$p" "$M/$p"; done
ln -sfn "$ROOT/$D/bank_causal_nofield_fixedpos" "$R/bank_causal_nofield_fixedpos"
sed -i "s/stage90\/adni_width.py:04369a9e05ec/stage90\/adni_width.py:$(sha256sum "$R/stage90/adni_width.py" | cut -c1-12)/" "$R/stage405/job_train405.sh"
A=$R/adni
PYTHONPATH=$C/stage313:$C/stage405 $PY -c "import sys; from pathlib import Path; import check_copy313 as K; K.bank(Path(sys.argv[1]))" "$A/bank_n4_192" || exit 1
cd "$M" || exit 1
export S405_STEPS=6 S405_EVERY=2 S405_CELLS=2 S405_REBUILD=2 S405_DEVICE=cpu OMP_NUM_THREADS=4
FLAGS="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 2 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42 --device cpu"
for pair in "aeenc5:" "aerecon5:--recon-only --one-scan-type-at-a-time"; do
    run=adni_n4_192_codebatch_predict0_c512_20k_j3_${pair%%:*}_scanonly_s42
    PYTHONPATH=$D/stage405:$D/stage90:$D:out/regional_pilot_20261028/shim:. $PY "$D/stage405/warm.py" "$D/adni/bank_n4_192" "$D/adni/runs/$run" cold 6 2 $FLAGS ${pair#*:} > "$W/$run.log" 2>&1 || { tail -3 "$W/$run.log"; exit 1; }
done &
bash "$D/stage405/job_train405.sh" X | tail -n 1 | cut -c21-
SECONDS=0; bash "$D/stage405/job_train405.sh" F | cut -c1-220; echo "F: $SECONDS s"
SECONDS=0; bash "$D/stage405/job_train405.sh" G | cut -c1-220; echo "G: $SECONDS s"
wait
before=$(ls -l --time-style=full-iso "$A/stage405/exports" | sha256sum); bash "$D/stage405/job_train405.sh" F | tail -n 1 | cut -c21-; bash "$D/stage405/job_train405.sh" G | tail -n 1 | cut -c21-
[ "$before" = "$(ls -l --time-style=full-iso "$A/stage405/exports" | sha256sum)" ] && echo "a second start changes nothing"
ls "$A/stage405/exports" | tr '\n' ' '; echo; cat "$A/stage405/DONE_F" "$A/stage405/DONE_G"
PYTHONPATH=$D/stage405:$C/stage384 $PY - "$A" <<'EOT'
import json, shutil, sys
from pathlib import Path
import numpy as np
import read405 as R

a = Path(sys.argv[1]); o = a / "stage405"
R.END, R.EVERY, R.SAVED = 6, 2, {}
stop = int((o / "DONE_F").read_text())
shutil.copyfile(o / "exports" / f"{R.F_RUN}_step{stop:05d}.npz", a / R.Q.CODES["Rc0"])   # the reference people: this bank's
bad = []
real = R.join.__code__
import types
def join(o, a):  # the made-up R1 stops where it stops
    src = Path(R.__file__).read_text().replace('    if r1_stop != 16000:\n        raise SystemExit(f"G2 FAILS: R1\'s stop is {r1_stop}, not the 16,000 of its saved code")\n', "")
    assert "r1_stop != 16000" not in src
    scope = {"__name__": "trial"}
    sys.modules.pop("trial", None)
    exec(compile(src, "read405_trial", "exec"), scope)
    scope["END"], scope["EVERY"], scope["SAVED"] = 6, 2, {}
    return scope["join"](o, a)
for run, change, what in ((R.F_RUN, ('"jitter": "3.0"', '"jitter": "6.0"'), "F with another setting"), (R.G_RUN, ('"heldout_loss": ', '"heldout_loss": 9'), "G that starts elsewhere")):
    f = o / "runs" / run / "report.json"; keep = f.read_text(); assert change[0] in keep, change
    f.write_text(keep.replace(change[0], change[1], 1))
    try:
        join(o, a); bad.append(f"accepted: {what}")
    except SystemExit as e:
        print("refused:", str(e)[:260])
    f.write_text(keep)
    if (o / "join.json").exists(): bad.append("join.json written by a refused join")
join(o, a)
info = json.loads((o / "join.json").read_text())
for k, run, step in (("Fs", R.F_RUN, info["F's stop"]), ("Fe", R.F_RUN, 6), ("Gs", R.G_RUN, info["F's stop"]), ("Ge", R.G_RUN, 6)):
    d, e = np.load(o / "chosen" / f"{k}.npz"), np.load(o / "exports" / f"{run}_step{step:05d}.npz")
    if d["code_train"].shape != (2, 64, 512) or not np.array_equal(d["code_val"], e["code_val"]): bad.append(k)
if info["F's stop"] != stop: bad.append("the job's stop and the join's differ")
print(json.dumps(info)[:1500])
print("TRIAL 405", "FAILS " + str(bad) if bad else "PASSES")
EOT
