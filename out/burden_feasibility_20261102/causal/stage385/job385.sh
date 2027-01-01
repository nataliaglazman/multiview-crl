#!/bin/bash
# Stage 385 on Run:ai: one A100 job, five autoencoders (10 units, seeds 66-70, 20,000 steps, encoder input moved by up to 2 voxels / 3 degrees, target unmoved), side by
# side with 3 CPU threads each, as stage 123. Each goes through stage 301's run_resumable.sh, so a moved job continues from its last save (every 1,000 steps).
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102 O=$PWD/out/burden_feasibility_20261102/stage385
trap 'c=$?; echo "$(date "+%F %T") $(hostname) exit $c" >> "$O/logs/exits.txt"' EXIT
mkdir -p $O/logs
check() { [ "$(sha256sum "$D/$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }; }
check stage385/train385.py b5f6858c196c
check stage123/ae_bank.py 755cbae2615f
check warm.py 69506dc92387
check reference/flags.txt a23eea8a2191
check stage301/run_resumable.sh 66e1cef73170
check stage301/resume301.py da1d4f253b04
export PYTHONPATH=$D:$D/stage123:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
P=ssl_ae_recon_jit2rot3_restail_t104_causal_nofield_fixedpos_c10_20k_a100_s
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -1)
echo "$(date '+%F %T') START stage 385 on $(hostname) ($gpu)"
pids=()
for s in 66 67 68 69 70; do
    HEADER="$(date '+%F %T') $P$s on $(hostname) ($gpu): stage 385, train385.py b5f6858c196c" bash $D/stage301/run_resumable.sh $D/logs/$P$s.log $D/runs/$P$s $O/aside -- \
        python $O/train385.py $D/bank_causal_nofield_fixedpos $D/runs/$P$s 20000 2000 --content-units 10 --seed $s --jitter 2 --rotate 3 --resume-every 1000 &
    pids+=($!)
done
bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done
for s in 66 67 68 69 70; do grep -qx DONE $D/logs/$P$s.log || { echo "seed $s did not finish"; bad=1; }; done
[ $bad = 0 ] || { echo "$(date '+%F %T') not every run finished"; exit 1; }
echo DONE > $O/DONE; echo "$(date '+%F %T') stage 385: DONE"
