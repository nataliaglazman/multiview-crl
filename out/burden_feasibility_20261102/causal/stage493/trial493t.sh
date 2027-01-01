#!/bin/bash
# Stage 493, part 2: the training's job script on part 1's made-up scans (64 voxels), on the PC's card, deterministic. Two halves, each in its own copy of the made-up world (made by trial493.sh), so that they can run at once:
#   bash trial493t.sh WORLD kill       a kill and a second start, a third start, and the same run without a kill
#   bash trial493t.sh WORLD refuse     gate M, and what has to be refused
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); S0=$S C=$S/.. D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 HALF=${2:?kill or refuse}
M=$W/checkout; R=$M/$D; [ -s "$R/adni/stage493/asked_D.npz" ] || { echo "no made-up world"; exit 1; }
rm -rf "$R"/stage276 "$R"/stage421 "$R"/adni/stage493/net "$W/bint" "$R"/adni/runs/*n4_192* "$R"/adni/logs/*n4_192* "$R"/adni/preempted/*493* "$R/stage493/approved_s1"
mkdir -p "$R"/{stage276,stage421} "$W/bint" "$R"/adni/{runs,logs,preempted}
cp "$C"/stage421/{local421,warm}.py "$R/stage421/"; cp "$C"/stage276/{warm.py,export276.py} "$R/stage276/"; cp "$S"/{run493.py,job_train493.sh} "$R/stage493/"; cp "$C/stage301/det301.py" "$W/bint/"
$PY -c "
import sys, numpy as np
a, b = np.arange(64) // 8, np.arange(64) // 16
np.savez(sys.argv[1], GEO256=(a[:, None, None] * 32 + a[None, :, None] * 4 + b[None, None, :]).astype(np.int16))" "$R/stage421/boxes421.npz"
printf '#!/bin/bash\ncase "$1 ${2:-}" in *run493.py" train"|*stage276/warm.py*) exec %s %s/bint/det301.py "$@" ;; esac\nexec %s "$@"\n' $PY "$W" $PY > "$W/bint/python"; chmod +x "$W/bint/python"
freeze() { (cd "$R/stage493" && sha256sum run493.py job_train493.sh > frozen2.sha256); }
freeze; export PATH=$W/bint:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
cd "$M" || exit 1
A=$D/adni SHIM=out/regional_pilot_20261028/shim:. S=adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42; RUN=${S/_c512_/_aimalign493_c512_}; J=$D/stage493/job_train493.sh O=$A/stage493/net
export S493_STEPS=1200 S493_EVERY=200 S493_REBUILD=100 S493_CARD=20000 S493_BOXES_SHA=$(sha256sum $D/stage421/boxes421.npz | cut -c1-12) S493_ASKED_SHA=$(sha256sum $A/stage493/asked_D.npz | cut -c1-12) S418_LOOK=200 S418_TASK_EVERY=300
PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM python $D/stage276/warm.py $A/bank_n4_192 $A/runs/$S cold 1200 200 --pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce \
    --predict-weight 0 --content-units 512 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42 > $A/logs/$S.log 2>&1
echo "partner: $(grep -a 's/step' $A/logs/$S.log | tail -n 1) $(tail -n 1 $A/logs/$S.log | cut -c1-120)"
last() { tail -n 1 | cut -c1-300; }
if [ $HALF = kill ]; then
echo "--- 1. killed after step 650, then started again"
setsid bash $J 42 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 3000); do grep -qaE '^step +650 ' $A/logs/$RUN.log 2> /dev/null && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed; seconds kept: $(cat $O/seconds_s42)"
bash $J 42 >> "$W/job.log" 2>&1; cut -c1-330 "$W/job.log"; grep -a '^resumed' $A/logs/$RUN.log | cut -c1-120; bash $J 42 | last; ls $O/exports $O/curves
grep -aE '^(stage|aim|small|second|gate|most)' $A/logs/$RUN.log | cut -c1-230
echo "--- 2. the same without a kill"
mkdir "$W/once.$$"; mv $O "$W/once.$$/net"; mv $A/runs/$RUN $A/logs/$RUN.log "$W/once.$$/"
bash $J 42 | last
python - "$W/once.$$/$RUN" $A/runs/$RUN <<'EOT'
import sys, torch
a, b = (torch.load(f"{p}/model_01200.pt", map_location="cpu") for p in sys.argv[1:])
flat = lambda d, at="": {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, f"{at}{k}.").items() if isinstance(v, dict) else {f"{at}{k}": v}.items())}
a, b = flat(a), flat(b)
far = max(float((a[k].double() - b[k].double()).abs().max()) for k in a if torch.is_tensor(a[k]) and a[k].is_floating_point())
print("stopped and gone on, against never stopped: largest difference of any weight", far, "over", len(a), "tensors, same names", a.keys() == b.keys())
EOT
rm -rf $O $A/runs/$RUN; mv "$W/once.$$/net" $O; mv "$W/once.$$/$RUN" $A/runs/; mv "$W/once.$$/$RUN.log" $A/logs/; rm -rf "$W/once.$$"; echo TRIAL DONE; exit 0
fi
echo "--- 3. what has to be refused"
bash $J 1 | last; bash $J 7 | last
again() { rm -rf $O $A/runs/$RUN $A/logs/$RUN.log $A/runs/$RUN.stopped; }
again; S493_LIMIT=960 bash $J 42 | last; bash $J 42 | last; echo "steps before gate M: $(grep -a 's/step' $A/logs/$RUN.log | tail -n 1 | cut -c1-90); $(grep -a '^gate M' $A/logs/$RUN.log)"
again; S493_CARD=99999 bash $J 42 | last; S493_ASKED_SHA=000000000000 bash $J 42 | last
echo "x" >> $D/stage493/run493.py; bash $J 42 | last; cp "$S0/run493.py" $D/stage493/
$PY - $A <<'EOT'
import sys, numpy as np
A = sys.argv[1]
with np.load(f"{A}/stage493/asked_D.npz") as d:
    x = {k: d[k] for k in d.files}
np.savez(f"{A}/stage493/asked_other.npz", **{**x, "ids": "0" * 64})
np.savez(f"{A}/stage493/asked_two.npz", **{**x, "parts_0": np.array(["2w"]), "parts_1": np.array(["2w"])})
EOT
T=$D/stage493:$D/stage421:$D/stage481:$D/stage476:$D/stage90:$D:$SHIM F="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed"
export S421_BOXES=$D/stage421/boxes421.npz
try() { echo "$1: $(PYTHONPATH=$T python $D/stage493/run493.py train $2 $A/bank_n4_192 $A/runs/$3 cold 200 200 $4 2>&1 | tail -n 1 | cut -c1-200)"; }
try "other people's numbers" $A/stage493/asked_other.npz $RUN "$F 42"; try "other numbers" $A/stage493/asked_two.npz $RUN "$F 42"; try "another seed than the name's" $A/stage493/asked_D.npz $RUN "$F 1"
try "stage 481's name" $A/stage493/asked_D.npz ${RUN/493/481} "$F 42"; try "smaller moves" $A/stage493/asked_D.npz $RUN "${F/--jitter 3/--jitter 1.5} 42"
rm -f $A/stage493/asked_other.npz $A/stage493/asked_two.npz; again
echo TRIAL DONE
