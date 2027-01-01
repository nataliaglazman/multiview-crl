#!/bin/bash
# Stage 430's training job script itself on made-up scans (32 voxels, processor only): all four settings, a kill after a save, a third start, spoilt inputs.   bash trialt430.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=${C:-$S/..}; cd "${ROOT:-$S/../../../..}" || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python} W=$1 T=${T:-2} WIDTH=${WIDTH:-/data/natalia/stage415_trial/in/adni_width.py}
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage430,stage428,stage415,stage333,stage305,stage301,stage228,stage90,adni/logs,adni/runs,adni/stage212} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,local430.py,whole430.py,job_train430.sh} "$R/stage430/"; cp "$C/stage428/check428.py" "$R/stage428/"; cp "$C"/stage415/{local415.py,warm.py,whole415.py} "$R/stage415/"; cp "$C/stage333/whole333.py" "$R/stage333/"; cp "$C/stage305/region305.py" "$R/stage305/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"; cp "$WIDTH" "$R/stage90/adni_width.py"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$R/adni" <<'EOT'
import sys
from pathlib import Path
import numpy as np
a, rng, n0 = Path(sys.argv[1]), np.random.default_rng(4), 0
b = a / "bank_n4_96"; b.mkdir(); (b / "bank_meta.json").write_text("{}")
for split, n in (("train", 160), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(b / f"{split}_{view}.npy", (sign * shared + 1.2 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(b / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
grid = lambda edge: (lambda at, n: (at[:, None, None] * n * n + at[None, :, None] * n + at[None, None, :]).astype(np.int16))(np.arange(32) // edge, 32 // edge)
np.savez(a / "stage212/parcels212.npz", GEO256=grid(16))
half = np.broadcast_to((np.arange(32) // 16)[:, None, None], (32,) * 3).astype(np.int16)
np.savez(a.parent / "stage430/boxes430.npz", G64=half, G256=grid(16), G1024=grid(8), CELL=grid(4))
EOT
printf '#!/bin/bash\nexport OMP_NUM_THREADS='$T' MKL_NUM_THREADS='$T' OPENBLAS_NUM_THREADS='$T'\ncase "$1 ${2:-}" in *whole4*.py" train"|*whole333.py" train") exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
cp "${DET:-$C/stage301/det301.py}" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage430 SHIM=out/regional_pilot_20261028/shim:.
export S430_STEPS=600 S430_EVERY=100 S430_SAVE=50 S430_REBUILD=100 S430_BOXES_SHA=$(sha256sum $D/stage430/boxes430.npz | cut -c1-12)
F="--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5"
N=adni_n4_96_codebatch_predict0_ E=20k_j1p5_aeenc_scanonly_s42; REST=$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
S415_BOXES=$A/stage212/parcels212.npz PYTHONPATH=$D/stage415:$REST python $D/stage415/whole415.py train 4 $A/bank_n4_96 $A/runs/${N}small256w4_c512_$E cold 600 100 $F --content-units 512 --resume-every 50 > $A/logs/${N}small256w4_c512_$E.log 2>&1; echo "stage 415: $(tail -n 1 $A/logs/${N}small256w4_c512_$E.log)"
job() { bash $D/stage430/job_train430.sh "$@"; }
last() { tail -n 1 | cut -c1-300; }
RUN=${N}small1024w4_c512_$E
setsid bash $D/stage430/job_train430.sh 1024 42 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 18000); do [ -e $A/runs/$RUN/model_00200.pt ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; pkill -9 -f "$W/bin/det301.py"; wait $pid 2> /dev/null; echo "killed after step 200; seconds kept: $(cat $O/seconds_1024_s42)"
job 1024 42 >> "$W/job.log" 2>&1; cut -c1-420 "$W/job.log"; grep -c '^resumed at step' $A/logs/$RUN.log; job 1024 42 | last
S430_BOXES=$D/stage430/boxes430.npz PYTHONPATH=$D/stage430:$D/stage415:$REST python $D/stage430/whole430.py train 1024 $A/bank_n4_96 "$W/unbroken_small1024w4_j1p5_s42" cold 600 100 $F --content-units 512 > "$W/unbroken.log" 2>&1
"$PY" -c "
import torch; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$A/runs/$RUN/model_00600.pt','$W/unbroken_small1024w4_j1p5_s42/model_00600.pt')]
print('stopped and continued = unbroken:', all(torch.equal(a[p][k],b[p][k]) for p in ('model','small') for k in a[p]))"
for k in 64 avg cell; do job $k 42 | cut -c1-420; grep -a '^stage 430 setting\|^small matches: ' $A/logs/${N}small${k}w4_c512_$E.log | cut -c1-200; done; ls $O/exports
rm $O/DONE_64_s42; L=$A/logs/${N}small64w4_c512_$E.log; sed -i.keep 's/^stage 430 setting 64/stage 430 setting avg/' $L; echo "SPOILT setting: $(job 64 42 | last)"; mv $L.keep $L
echo 4490 > $O/seconds_64_s42; echo "TIME USED UP: $(job 64 42 | last)"; echo 0 > $O/seconds_64_s42
sed -i.keep -E 's/^(step +250 global )[0-9.]+/\19.999/' $A/logs/${N}small256w4_c512_$E.log; rm $O/repeat_s42.json; echo "SPOILT stage 415's loss: $(job 64 42 | last)"
echo "other setting: $(job 300 42 | last)"; echo "SPOILT boxes: $(S430_BOXES_SHA=000000000000 job 64 42 | last)"; echo x >> $D/stage430/NOTES.md; echo "SPOILT rules: $(job 64 42 | last)"
