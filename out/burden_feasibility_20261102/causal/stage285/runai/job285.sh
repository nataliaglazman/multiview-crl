#!/bin/bash
# Stage 285 on Run:ai (rules in causal/stage285/NOTES.md, written 21 Dec 08:25 before any result). Seeds 168-170 moved
# from CREATE's queue at the user's request on 21 Dec, before any result. One seed: create/job.sbatch's command
# unchanged (stage 275's parcel_warm.py through runai_warm.sh, --code-neighbours 1999), run from the cluster checkout's
# root, so the run and its log copy back as they are. A run Run:ai restarts (preemption or a crash) has a log without
# DONE: it is moved aside first, so the failed attempt's log is kept (runai_warm.sh would overwrite it), and the run
# trains again from step 0.
#   bash out/burden_feasibility_20261102/stage285/job285.sh SEED      (SEED 168, 169 or 170)
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
seed=${1:?usage: job285.sh SEED}
case " 168 169 170 " in *" $seed "*) ;; *) echo "REFUSED: seed $seed is not one of the moved seeds"; exit 2 ;; esac
P=ssl_geo16pb_untied_nores_nb1999_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100
n=${P}_s$seed
for pair in stage275/parcel_warm.py:22520b9ab5dd stage275/geo_parcels151.npz:51c60fb303c7 \
    stage145/crop_warm.py:9f5e68d281c0 runai_warm.sh:b2f9225b1a2a; do
    f=${pair%%:*}
    [ "$(sha256sum $D/$f | cut -c1-12)" = "${pair##*:}" ] || { echo "REFUSED: $D/$f is not ${pair##*:}"; exit 2; }
done
echo "$(date '+%F %T') seed $seed on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
python -c "import torch; torch.ones(1, device='cuda'); print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))" \
    || { echo "FAILED: PyTorch cannot use the GPU of $(hostname)"; exit 1; }
if [ -e $D/logs/$n.log ] && ! grep -qE '^(TEST|DONE)' $D/logs/$n.log; then
    Q=$D/stage285/preempted/${n}_$(date +%m%d_%H%M%S)
    mkdir -p $Q
    mv $D/logs/$n.log $Q/
    if [ -e $D/runs/$n ]; then mv $D/runs/$n $Q/; fi
    echo "$(date '+%F %T') $n had a partial run (preempted or crashed): moved to $Q; training again from step 0"
fi
WARM=stage275/parcel_warm.py THREADS=8 bash $D/runai_warm.sh "$n" $D/bank_causal_nofield_fixedpos 40000 2000 \
    --seed "$seed" --parcels $D/stage275/geo_parcels151.npz --key geometric --keep-step 20000 --parcel-batches --untied \
    --no-residual --code-neighbours 1999 --device cuda
status=$?
echo "$(date '+%F %T') seed $seed: $(tail -n 1 $D/logs/$n.log)"
[ $status -eq 0 ] && [ "$(tail -n 1 $D/logs/$n.log)" = DONE ] || exit 1
