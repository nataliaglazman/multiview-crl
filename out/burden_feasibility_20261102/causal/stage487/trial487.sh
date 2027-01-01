#!/bin/bash
# Stage 487's own job scripts on made-up scans of 32 voxels (lab PC), beginning where stage 486's rehearsal ended.   bash trial487.sh partners WORK | jobs WORK
#   partners: made-up usual networks of seeds 1 and 2, and stand-ins for LD (those with noise).   jobs: both jobs side by side, few processes.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); D=out/burden_feasibility_20261102 W=$2; M=$W/checkout; R=$M/$D A=$D/adni SHIM=out/regional_pilot_20261028/shim:.
[ -s "$R/adni/stage486/answer.json" ] || { echo "stage 486's rehearsal is not there"; exit 1; }
export PATH=$W/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore S409_TRAIN=72 S409_PROCS=2 S476_TRIAL=1 S476_STEP=200 T=200 E=100
cd "$M" || exit 1
if [ "$1" = partners ]; then
    one() {
        local s=$1 N=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$1 K
        rm -rf "${A:?}/runs/$N"
        PYTHONPATH=$D/stage301:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python $D/stage333/whole333.py train $A/bank_n4_96 $A/runs/$N cold $T $E --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 \
            --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches $E --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed $s --jitter 1.5 --resume-every $((E / 2)) > $A/logs/$N.log 2>&1
        echo "partner of seed $s: $(tail -n 1 $A/logs/$N.log)"
        mkdir -p $A/stage333/ckpt/${N}_step00200; K=$A/stage333/ckpt/${N}_step00200; cp $A/runs/$N/report.json $K/; ln -sfn "$(realpath $A/runs/$N)/model_00200.pt" $K/model.pt
        PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python $D/stage228/export228.py $A/stage333/exports $K > "$W/export_$s.log" 2>&1 || tail -n 2 "$W/export_$s.log"
        python - "$A" "$N" $s <<'EOT'
import sys
from pathlib import Path
import numpy as np
a, n = Path(sys.argv[1]), sys.argv[2]
d = dict(np.load(a / f"stage333/exports/{n}_step00200.npz")); rng = np.random.default_rng(int(sys.argv[3]))
np.savez(a / "stage418p/exports" / (n.replace("predict0_", "predict0_aimlocal418_small256w0_") + "_step00200.npz"), **{k: v + .2 * v.std() * rng.normal(size=v.shape).astype(np.float32) if k.startswith("code_") else v for k, v in d.items()})
EOT
    }
    one 1 & one 2 & wait
    echo PARTNERS DONE; exit 0
fi
rm -rf "${R:?}/stage487" "${R:?}/adni/stage487" "${R:?}"/adni/runs/*aimalign481*_s[12] "${R:?}"/adni/logs/*aimalign481*_s[12].log "${R:?}"/adni/preempted/*aimalign481*_s[12]*
mkdir -p "$R/stage487" "$R/adni/stage487"; cp "$S"/*.py "$S"/*.sh "$S"/RULES.md "$R/stage487/"
sed -i -e '/^for pair in/,/^done/d' -e 's# stage418u/frozen_u.sha256##' -e 's/--jobs [0-9]/--jobs 2/' "$R/stage487/job487.sh"; sed -i '/^for pair in stage305/,/^done/d' "$R/stage487/train487.sh"
(cd "$R/stage487" && sha256sum RULES.md *.py *.sh > frozen.sha256)
export S415_STEPS=$T S415_EVERY=$E S415_SAVE=50 S415_REBUILD=$E S415_AT=$T S418_LOOK=$E S418_TASK_EVERY=100 S415_LIMIT=1500 S415_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
O=$A/stage487
echo "seed 42: $(bash $D/stage487/job487.sh 42 | tail -n 1 | cut -c21-)"
for s in 1 2; do mkdir -p $O/s$s/logs; touch $O/s$s/logs/score487_protocol.done; bash $D/stage487/job487.sh $s > "$W/job487_$s.log" 2>&1 & done; wait
for s in 1 2; do echo "== job of seed $s"; cut -c1-250 "$W/job487_$s.log"; done
echo; cut -c1-260 $O/answer.txt; echo; cat $O/recount.txt
echo "again, all done: $(bash $D/stage487/job487.sh 1 | tail -n 2 | cut -c21-120 | tr '\n' ';')"
echo TRIAL DONE
