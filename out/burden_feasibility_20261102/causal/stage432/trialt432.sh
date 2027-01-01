#!/bin/bash
# Stage 432's training job script itself on made-up scans (32 voxels, processor only): a kill after a save, a third start, spoilt inputs; the drawing target checked by a direct sum.   bash trialt432.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$S/..; cd "$S/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 T=2 WIDTH=/data/natalia/stage415_trial/in/adni_width.py
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage432,stage344,stage333,stage305,stage301,stage90,adni/logs,adni/runs} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,warm.py,whole432.py,job_train432.sh} "$R/stage432/"; cp "$C/stage333/whole333.py" "$R/stage333/"; cp "$C/stage305/region305.py" "$R/stage305/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$WIDTH" "$R/stage90/adni_width.py"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$R/adni" <<'EOT'
import sys
from pathlib import Path
import numpy as np
b, rng, n0 = Path(sys.argv[1]) / "bank_n4_96", np.random.default_rng(4), 0
b.mkdir(); (b / "bank_meta.json").write_text("{}")
for split, n in (("train", 160), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    shared[:, :3] = 0  # empty edge, so that a move shows
    for view, sign in (("t1", 1), ("flair", -1)):
        x = sign * shared + .3 * rng.standard_normal(shared.shape, dtype=np.float32)
        x[shared == 0] = 0
        np.save(b / f"{split}_{view}.npy", x.astype(np.float16))
    np.save(b / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
EOT
printf '#!/bin/bash\nexport OMP_NUM_THREADS='$T' MKL_NUM_THREADS='$T' OPENBLAS_NUM_THREADS='$T'\ncase "$1 ${2:-}" in *whole4*.py" train"|*whole333.py" train") exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
cp "$C/stage301/det301.py" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage432 SHIM=out/regional_pilot_20261028/shim:.
export S432_STEPS=200 S432_EVERY=50 S432_SAVE=25 S432_REBUILD=50
F="--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 50 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --recon-only"
N=adni_n4_96_codebatch_predict0_ E=c512_20k_j1p5_aerecon_scanonly_s42; REST=$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
PYTHONPATH=$D/stage301:$REST python $D/stage333/whole333.py train $A/bank_n4_96 $A/runs/$N$E cold 200 50 $F --resume-every 25 > $A/logs/$N$E.log 2>&1; echo "stage 344: $(tail -n 1 $A/logs/$N$E.log)"
PYTHONPATH=$D/stage432:$REST python $D/stage432/whole432.py train $A/bank_n4_96 $W/plain_j1p5_s42 cold 200 50 $F > $W/plain.log 2>&1
last() { tail -n 1 | cut -c1-300; }
same() { "$PY" -c "
import torch; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$1','$2')]
print('$3', all(torch.equal(x[k],y[k]) for x,y in ((a['model'],b['model']),(a['recon']['decoders'],b['recon']['decoders'])) for k in x))"; }
same $A/runs/$N$E/model_00200.pt $W/plain_j1p5_s42/model_00200.pt "without --recon-other the trainer is that of stage 344, bit for bit:"
job() { bash $D/stage432/job_train432.sh "$@"; }
RUN=${N}drawsother_$E
setsid bash $D/stage432/job_train432.sh 42 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 18000); do [ -e $A/runs/$RUN/model_00100.pt ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; pkill -9 -f "$W/bin/det301.py"; wait $pid 2> /dev/null; echo "killed after step 100; seconds kept: $(cat $O/seconds_s42)"
job 42 >> "$W/job.log" 2>&1; cut -c1-420 "$W/job.log"; grep -c '^resumed at step' $A/logs/$RUN.log; job 42 | last
PYTHONPATH=$D/stage432:$REST python $D/stage432/whole432.py train $A/bank_n4_96 $W/unbroken_drawsother_j1p5_s42 cold 200 50 $F --recon-other > $W/unbroken.log 2>&1
same $A/runs/$RUN/model_00200.pt $W/unbroken_drawsother_j1p5_s42/model_00200.pt "stopped and continued = unbroken:"
PYTHONPATH=$D/stage432:$REST "$PY" $S/target432.py $A $A/runs/$RUN $A/runs/$N$E $W/picture.png 2>&1 | tail -n 6
rm $O/DONE_s42; L=$A/logs/$RUN.log; sed -i.keep 's/^stage 432: each scan/each scan/' $L; echo "SPOILT line: $(job 42 | last)"; mv $L.keep $L
echo 5390 > $O/seconds_s42; echo "TIME USED UP: $(job 42 | last)"; echo 0 > $O/seconds_s42
P=$A/runs/$N$E/report.json; cp $P $W/p.json; sed -i 's/"rotate": "3.0"/"rotate": "2.0"/' $P; cmp -s $P $W/p.json && echo "NOT SPOILT"; echo "SPOILT partner: $(job 42 | last)"; cp $W/p.json $P
echo x >> $D/stage432/NOTES.md; echo "SPOILT rules: $(job 42 | last)"
echo TRIAL DONE
