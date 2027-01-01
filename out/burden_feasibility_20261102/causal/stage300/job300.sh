#!/bin/bash
# Stage 300 on Run:ai (rules in causal/stage300/NOTES.md, written 21 Dec 18:49 before any code or result). One parcel
# and seed: stage 293's job293.sh train command for Eg10 unchanged but the bank (stage 267's warm.py cee2a4d38d02 on the
# parcel's masked bank, 8 units, 31 code neighbours, 20,000 steps), run from the cluster checkout's root with the PC's
# relative paths, so the run's recorded arguments are the PC's form. Then stage 277's bundle277.py (5d61926d4a48),
# unchanged, writes the run's trained and untrained bundles here on the cluster (the PC cannot hold the banks), and a
# done mark. A restarted job (preemption or a crash) moves a partial run aside with its log and trains again from step
# 0; a run that finished training but not its bundles is bundled again.
#   bash out/burden_feasibility_20261102/stage300/job300.sh PARCEL SEED      (PARCEL g00-g08 or g11-g15; SEED 166-170)
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
O=$D/stage300
PARCEL=${1:?usage: job300.sh PARCEL SEED}
SEED=${2:?usage: job300.sh PARCEL SEED}
case $PARCEL in g0[0-8] | g1[1-5]) ;; *) echo "REFUSED: $PARCEL is not one of stage 300's 14 parcels"; exit 2 ;; esac
case " 166 167 168 169 170 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
n=${P}_${PARCEL}_codebatch_predict0_c8_20k_s$SEED
WARM=$D/stage267/warm.py
BUNDLE=$D/stage277/bundle277.py
BANK=$D/bank_causal_nofield_fixedpos_$PARCEL
[ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "REFUSED: $WARM is not stage 267's cee2a4d38d02"; exit 2; }
[ "$(sha256sum $BUNDLE | cut -c1-12)" = 5d61926d4a48 ] || { echo "REFUSED: $BUNDLE is not stage 277's 5d61926d4a48"; exit 2; }
cmp -s $BANK/manifest.json $O/banks/manifest_$PARCEL.json || { echo "REFUSED: $BANK's manifest is not the PC's"; exit 2; }
for f in train val test; do
    for v in t1_04 flair; do test -f $BANK/${f}_$v.npy || { echo "REFUSED: $BANK lacks ${f}_$v.npy"; exit 2; }; done
    for v in vox zc cells; do test -L $BANK/${f}_$v.npy -a -e $BANK/${f}_$v.npy || { echo "REFUSED: $BANK/${f}_$v.npy"; exit 2; }; done
done
mkdir -p $D/runs $D/logs $O/bundles $O/logs
if [ -e $O/DONE_${PARCEL}_s$SEED ]; then echo "$n is already done"; exit 0; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [ -e $D/runs/$n/report.json ] && [ -e $D/logs/$n.log ] && grep -qx DONE $D/logs/$n.log; then
    echo "$(date '+%F %T') $n finished training before a restart; bundling again"
else
    if [ -e $D/runs/$n ] || [ -e $D/logs/$n.log ]; then
        Q=$O/preempted/${n}_$(date +%m%d_%H%M%S)
        mkdir -p $Q
        for f in $D/runs/$n $D/logs/$n.log; do if [ -e $f ]; then mv $f $Q/; fi; done
        echo "$(date '+%F %T') $n had a partial run (preempted or crashed): moved to $Q; training again from step 0"
    fi
    cmd=(python "$WARM" $BANK "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual
         --code-batches 500 --code-neighbours 31 --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
         --predict-weight 0 --content-units 8 --seed "$SEED")
    echo "$(date '+%F %T') start $n on $(hostname) ($gpu)"
    { echo "$(date '+%F %T') $n on $(hostname) ($gpu): stage 300 on Run:ai, warm.py cee2a4d38d02, ${cmd[*]:1}"
      PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${cmd[@]}"; } > $D/logs/$n.log 2>&1
    grep -qx DONE $D/logs/$n.log || { echo "$n did not finish: no DONE line in its log"; exit 1; }
fi
python - "$D/runs/$n/report.json" "$BANK" <<'EOF'
import json, sys
a = json.load(open(sys.argv[1]))["args"]
want = {"bank": sys.argv[2], "content_units": "8", "cut_residual": "True", "backbone": "ae", "code_neighbours": "31",
        "t1key": "t1_04", "steps": "20000", "predict_weight": "0.0"}
bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
assert not bad, bad
print("report:", {k: a[k] for k in want})
EOF
for kind in trained untrained; do
    if [ $kind = untrained ]; then out=$O/bundles/$n.floor.npz; flag=--untrained; else out=$O/bundles/$n.npz; flag=; fi
    rm -f "$out" "$out.part.npz"
    PYTHONPATH=$D/stage267:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 python $BUNDLE $D/runs/$n "$out.part.npz" \
        $flag > $O/logs/bundle_${kind}_${PARCEL}_s$SEED.log 2>&1 \
        || { echo "$n: the $kind bundle failed (log $O/logs/bundle_${kind}_${PARCEL}_s$SEED.log)"; exit 1; }
    python - "$out.part.npz" <<'EOF'
import sys
import numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
assert d["emb_view1"].shape == (1000, 8) and d["emb_view2"].shape == (1000, 8), (d["emb_view1"].shape, d["emb_view2"].shape)
assert np.isfinite(d["emb_view1"]).all() and np.isfinite(d["emb_view2"]).all()
print(sys.argv[1], "1000 rows, 8 units a view")
EOF
    mv "$out.part.npz" "$out"
done
echo DONE > $O/DONE_${PARCEL}_s$SEED
echo "$(date '+%F %T') $n DONE"
