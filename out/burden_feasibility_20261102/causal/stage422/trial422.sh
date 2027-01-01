#!/bin/bash
# Stage 422's training job script itself on made-up scans (32 voxels, processor only): a kill after a save, going on, spoilt inputs.   bash trial422.sh WORK KIND
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$S/..; cd "$S/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 K=$2
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=${TRIAL_CARD:-} OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage422,stage276,stage90,adni/logs,adni/runs,adni/stage422} "$W/bin" "$M/out/regional_pilot_20261028"
cp -r "$S"/{usual,auto,check422.py,good422.py,train.sha256,job_train422.sh} "$R/stage422/"
cp "$C"/stage276/{warm.py,export276.py} "$R/stage276/"; cp /data/natalia/stage415_trial/in/adni_width.py "$R/stage90/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
for f in bank offsets agree; do echo '{}' > "$R/adni/stage422/$f.json"; done
"$PY" - "$R/adni" <<'EOT'
import sys
from pathlib import Path
import numpy as np
rng, n0 = np.random.default_rng(4), 0
old, new = Path(sys.argv[1]) / "bank_n4_192", Path(sys.argv[1]) / "bank_n4_192_aligned"
for b in (old, new):
    b.mkdir(); (b / "bank_meta.json").write_text("{}")
for split, n in (("train", 160), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    t1, fl = (s * shared + .3 * rng.standard_normal(shared.shape, dtype=np.float32) for s in (1, -1))
    np.save(old / f"{split}_t1.npy", t1.astype(np.float16)); np.save(old / f"{split}_flair.npy", np.roll(fl, 1, 1).astype(np.float16)); np.save(new / f"{split}_flair.npy", fl.astype(np.float16))
    np.save(old / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
    for x in ("t1", "ids"):
        (new / f"{split}_{x}.npy").symlink_to(f"../bank_n4_192/{split}_{x}.npy")
EOT
printf '#!/bin/bash\nexport OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2\ncase "$1" in *warm.py|*warm313.py) exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
printf "#!/bin/bash\nexit 1\n" > "$W/bin/nvidia-smi"; chmod +x "$W/bin/nvidia-smi"  # the PC card is too small for the job; none is used here
cp "$C/stage301/det301.py" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni SHIM=out/regional_pilot_20261028/shim:. O=$D/adni/stage422
export S422_STEPS=1200 S422_EVERY=120 S422_REBUILD=100 S422_FIRST=100
F="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42"
if [ "$K" = usual ]; then L=aeenc5 B=warm276; else L=aerecon5 B=warm313; F="$F --recon-only --one-scan-type-at-a-time"; fi
T=codebatch_predict0_c512_20k_j3_${L}_scanonly_s42; mkdir "$D/$B"; cp "$S/base/$B.py" "$D/$B/warm.py"
base() { PYTHONPATH=$D/$B:$D/stage90:$D:$SHIM python "$D/$B/warm.py" "$@" cold 1200 120 $F; }   # the saved partners' own trainer, unchanged
base $A/bank_n4_192 $A/runs/adni_n4_192_$T > $A/logs/adni_n4_192_$T.log 2>&1; echo "partner: $(tail -n 1 $A/logs/adni_n4_192_$T.log | cut -c1-200)"
job() { bash $D/stage422/job_train422.sh "$K"; }
last() { tail -n 1 | cut -c1-260; }
RUN=adni_n4_192aligned_$T
setsid bash $D/stage422/job_train422.sh $K > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 9000); do grep -qaE '^step +1050 ' $A/logs/$RUN.log 2> /dev/null && break; kill -0 $pid 2> /dev/null || break; sleep .2; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed at step 1,050 or after; seconds kept: $(cat $O/seconds_$K)"
job >> "$W/job.log" 2>&1; cut -c1-330 "$W/job.log"; grep -a '^resumed' $A/logs/$RUN.log | cut -c1-120; job | last; ls $O/exports $A/runs/$RUN
base $A/bank_n4_192_aligned "$W/unbroken" > "$W/unbroken.log" 2>&1
"$PY" -c "
import torch, numpy as np; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$A/runs/$RUN/model_01200.pt','$W/unbroken/model_01200.pt')]
print('stopped and continued = unbroken by the base trainer:', all(torch.equal(v, b['model'][k]) for k, v in a['model'].items()))
c={k:np.load('$O/exports/${K}_'+k+'.npz') for k in ('lined_on_lined','lined_on_current','current_on_lined')}
x,y,z=(c[k]['code_test'] for k in c); ax=[i for i,n in enumerate(x.shape) if n==2][0]
eq=[bool(np.array_equal(np.take(x,v,ax),np.take(y,v,ax))) for v in (0,1)]; print('code', x.shape, 'T1 codes the same whichever set is read, FLAIR codes not:', eq, '; other network differs:', not np.array_equal(x,z))"
again() { rm -rf $O/DONE_$K $O/repeat_$K.json $O/repeat; }
again; echo "TOO SLOW for its time: $(S422_LIMIT=$(($(cat $O/seconds_$K) + 640)) job | last)"
cp $A/logs/adni_n4_192_$T.log "$W/keep"; sed -i -E 's/^(step +50 global )[0-9.]+/\19.999/; s/^(step +50 global .*recon )[0-9.]+/\19.999/' $A/logs/adni_n4_192_$T.log; again; echo "SPOILT partner's loss: $(job | last)"; cp "$W/keep" $A/logs/adni_n4_192_$T.log
sed -i.keep 's/"seed": "42"/"seed": "42", "extra": "1"/' $A/runs/adni_n4_192_$T/report.json; echo "SPOILT partner's settings: $(job | last)"; mv $A/runs/adni_n4_192_$T/report.json.keep $A/runs/adni_n4_192_$T/report.json
echo '#' >> $D/stage422/check422.py; echo "SPOILT program: $(job | last)"
echo TRIAL ENDS
