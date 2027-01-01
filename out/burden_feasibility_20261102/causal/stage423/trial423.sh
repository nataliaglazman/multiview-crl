#!/bin/bash
# Stage 423's training job script itself on made-up scans (48 voxels): a kill after a save, going on, spoilt inputs.   TRIAL_CARD=0 bash trial423.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$S/..; cd "$S/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=${TRIAL_CARD:-} OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage423,stage333,stage305,stage301,stage228,stage90,adni/logs,adni/runs,adni/stage423} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{check423.py,good423.py,train.sha256,job_train423.sh} "$R/stage423/"; cp "$C"/stage333/whole333.py "$R/stage333/"; cp "$C"/stage305/region305.py "$R/stage305/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"; cp /data/natalia/stage415_trial/in/adni_width.py "$R/stage90/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
for f in bank agree; do echo '{}' > "$R/adni/stage423/$f.json"; done
"$PY" - "$R/adni" <<'EOT'
import sys
from pathlib import Path
import numpy as np
rng, n0 = np.random.default_rng(4), 0
old, new = Path(sys.argv[1]) / "bank_n4_96", Path(sys.argv[1]) / "bank_n4_96_aligned"
for b in (old, new):
    b.mkdir(); (b / "bank_meta.json").write_text("{}")
for split, n in (("train", 160), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 6, 6, 6), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    t1, fl = (s * shared + .3 * rng.standard_normal(shared.shape, dtype=np.float32) for s in (1, -1))
    np.save(old / f"{split}_t1.npy", t1.astype(np.float16)); np.save(old / f"{split}_flair.npy", np.roll(fl, 1, 1).astype(np.float16)); np.save(new / f"{split}_flair.npy", fl.astype(np.float16))
    np.save(old / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
    for x in ("t1", "ids"):
        (new / f"{split}_{x}.npy").symlink_to(f"../bank_n4_96/{split}_{x}.npy")
EOT
printf '#!/bin/bash\nexport OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2\ncase "$1 ${2:-}" in *whole333.py" train") exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
printf '#!/bin/bash\nexit 1\n' > "$W/bin/nvidia-smi"; chmod +x "$W/bin/nvidia-smi"; cp "$C/stage301/det301.py" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage423 T=codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42
export S423_STEPS=600 S423_EVERY=60 S423_SAVE=100 S423_REBUILD=100 S423_FIRST=100
F="--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --resume-every 100"
base() { PYTHONPATH=$D/stage301:$D/stage305:$D/stage90:$D:out/regional_pilot_20261028/shim:. python $D/stage333/whole333.py train "$@" cold 600 60 $F; }
base $A/bank_n4_96 $A/runs/adni_n4_96_$T > $A/logs/adni_n4_96_$T.log 2>&1; echo "partner: $(tail -n 1 $A/logs/adni_n4_96_$T.log | cut -c1-200)"
job() { bash $D/stage423/job_train423.sh 42; }
last() { tail -n 1 | cut -c1-260; }
RUN=adni_n4_96aligned_$T
setsid bash $D/stage423/job_train423.sh 42 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 9000); do grep -qaE '^step +350 ' $A/logs/$RUN.log 2> /dev/null && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed at step 350 or after; seconds kept: $(cat $O/seconds_s42)"
job >> "$W/job.log" 2>&1; cut -c1-330 "$W/job.log"; grep -a '^resumed' $A/logs/$RUN.log | cut -c1-120; job | last; ls $O/exports
base $A/bank_n4_96_aligned "$W/unbroken_j1p5_s42" > "$W/unbroken.log" 2>&1
"$PY" -c "
import torch, numpy as np; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$A/runs/$RUN/model_00600.pt','$W/unbroken_j1p5_s42/model_00600.pt')]
print('stopped and continued = unbroken:', all(torch.equal(v, b['model'][k]) for k, v in a['model'].items()))
x,y,z=(np.load('$O/exports/'+k+'_s42.npz')['code_test'] for k in ('lined_on_lined','lined_on_current','current_on_lined'))
ax=[i for i,n in enumerate(x.shape) if n==2][0]; print('code', x.shape, 'T1 codes the same whichever set is read, FLAIR codes not:', [bool(np.array_equal(np.take(x,v,ax),np.take(y,v,ax))) for v in (0,1)], '; other network differs:', not np.array_equal(x,z))"
again() { rm -rf $O/DONE_s42 $O/repeat_s42.json $O/repeat; }
again; echo "TOO SLOW for its time: $(S423_LIMIT=$(($(cat $O/seconds_s42) + 250)) job | last)"
cp $A/logs/adni_n4_96_$T.log "$W/keep"; sed -i -E 's/^(step +50 global )[0-9.]+/\19.999/' $A/logs/adni_n4_96_$T.log; again; echo "SPOILT partner's loss: $(job | last)"; cp "$W/keep" $A/logs/adni_n4_96_$T.log
sed -i.keep 's/"seed": "42"/"seed": "42", "extra": "1"/' $A/runs/adni_n4_96_$T/report.json; echo "SPOILT partner's settings: $(job | last)"; mv $A/runs/adni_n4_96_$T/report.json.keep $A/runs/adni_n4_96_$T/report.json
echo '#' >> $D/stage423/check423.py; echo "SPOILT program: $(job | last)"
echo TRIAL ENDS
