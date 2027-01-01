#!/bin/bash
# Stage 415's training job script itself on made-up scans (32 voxels, processor only): the job killed after a save and started again, a third start, then spoilt inputs.   bash trialt415.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$S/..; cd "$S/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage415,stage333,stage305,stage301,stage228,stage90,adni/logs,adni/runs,adni/stage212} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,local415.py,warm.py,whole415.py,job_train415.sh} "$R/stage415/"; cp "$C/stage333/whole333.py" "$R/stage333/"; cp "$C/stage305/region305.py" "$R/stage305/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"; cp /data/natalia/stage415_trial/in/adni_width.py "$R/stage90/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$R/adni" <<'EOT'
import sys
from pathlib import Path
import numpy as np
a, rng, n0 = Path(sys.argv[1]), np.random.default_rng(4), 0
b = a / "bank_n4_96"; b.mkdir(); (b / "bank_meta.json").write_text("{}")
for split, n in (("train", 72), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(b / f"{split}_{view}.npy", (sign * shared + .4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(b / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
at = np.arange(32) // 16
np.savez(a / "stage212/parcels212.npz", GEO256=(at[:, None, None] * 4 + at[None, :, None] * 2 + at[None, None, :]).astype(int))
EOT
printf '#!/bin/bash\nexport OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3\ncase "$1 ${2:-}" in *whole415.py" train"|*whole333.py" train") exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
cp "$C/stage301/det301.py" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage415 SHIM=out/regional_pilot_20261028/shim:.
export S415_STEPS=500 S415_EVERY=100 S415_SAVE=50 S415_REBUILD=100 S415_BEST=300 S415_LIMIT=3000 S415_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
P=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42 N=adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s42
PYTHONPATH=$D/stage301:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python $D/stage333/whole333.py train $A/bank_n4_96 $A/runs/$P cold 500 100 --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 \
    --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --resume-every 50 > $A/logs/$P.log 2>&1
echo "partner: $(tail -n 1 $A/logs/$P.log)"
# the job script cannot shorten its repeat's rebuild steps apart, so the repeat (500 steps, evaluated once) uses the same 100
J="bash $D/stage415/job_train415.sh"
setsid $J 42 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 9000); do [ -e $A/runs/$N/model_00200.pt ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed after step 200; seconds kept: $(cat $O/seconds_s42)"
$J 42 >> "$W/job.log" 2>&1; cut -c1-330 "$W/job.log"; grep -c '^resumed at step' $A/logs/$N.log
before=$(ls -l --time-style=full-iso $O/exports | sha256sum); $J 42 | tail -n 1 | cut -c21-; [ "$before" = "$(ls -l --time-style=full-iso $O/exports | sha256sum)" ] && echo "a third start changes nothing"
ls $O/exports
# an unbroken run must give the same weights
H=$D/stage415; S415_BOXES=$A/stage212/parcels212.npz PYTHONPATH=$H:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python $H/whole415.py train 4 $A/bank_n4_96 "$W/unbroken_small256w4_j1p5_s42" cold 500 100 --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 \
    --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 > "$W/unbroken.log" 2>&1
"$PY" -c "
import torch; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$A/runs/$N/model_00500.pt','$W/unbroken_small256w4_j1p5_s42/model_00500.pt')]
print('stopped and continued = unbroken:', all(torch.equal(a[p][k],b[p][k]) for p in ('model','small') for k in a[p]))"
rm $O/DONE_s42; sed -i.keep 's/"small_matches": "4.0"/"small_matches": "2.0"/' $A/runs/$N/report.json; echo "SPOILT weight: $($J 42 | tail -n 1 | cut -c1-200)"; mv $A/runs/$N/report.json.keep $A/runs/$N/report.json
echo 2990 > $O/seconds_s42; echo "TIME USED UP: $($J 42 | tail -n 1 | cut -c1-200)"; echo 0 > $O/seconds_s42
sed -i.keep -E 's/^(step +250 global )[0-9.]+/\19.999/' $A/logs/$P.log; rm $O/repeat_s42.json; echo "SPOILT partner's loss: $($J 42 | tail -n 1 | cut -c1-220)"
echo x >> $D/stage415/NOTES.md; echo "SPOILT rules: $($J 42 | tail -n 1 | cut -c1-160)"
