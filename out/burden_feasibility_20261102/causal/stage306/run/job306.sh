#!/bin/bash
# Stage 306 on Run:ai (rules in causal/stage306/NOTES.md, written before this code or any result): one A100 job of five autoencoders of one width, side by
# side with 3 CPU threads each, as stages 123 and 136 ran theirs. Each run goes through stage 301's run_resumable.sh, so a job that Run:ai moves continues
# from its last save (every 1,000 steps); a finished run is left alone. Then the test people's codes are written, at the end and at step 20,000.
#   bash out/burden_feasibility_20261102/stage306/job306.sh UNITS SEED...
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=${D:-out/burden_feasibility_20261102} O=$D/stage306
trap 'c=$?; echo "$(date "+%F %T") $(hostname) exit $c" >> "$O/logs/exits.txt"' EXIT
mkdir -p $O/logs $O/bundles $D/runs $D/logs
check() { [ "$(sha256sum "$D/$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }; }
check stage306/train306.py 7b8b456a1a04
check stage123/ae_bank.py 755cbae2615f
check warm.py 69506dc92387
check reference/flags.txt a23eea8a2191
check stage301/run_resumable.sh 66e1cef73170
check stage301/resume301.py da1d4f253b04
check causal_bundle.py 02a598a26fc3
check code_audit.py c969414df558
check own_variation.py b610086e02d9
units=$1; shift
STEPS=${STEPS:-60000} EVERY=${EVERY:-2000} FLAT=${FLAT:-30000} KEEP=${KEEP:-20000} SAVE=${SAVE:-1000} EXTRA=${EXTRA:-}
BANK=$D/bank_causal_nofield_fixedpos P=ssl_ae_recon_restail_t104_causal_nofield_fixedpos
export PYTHONPATH=$D:$D/stage123:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -1)
echo "$(date '+%F %T') START stage 306 on $(hostname) ($gpu): $units units, seeds $*"
# gate P on this machine, once, before the five runs: 16 units, seed 76, 2,000 steps, new options off, against stage 136's run of 7 December
C=$O/check16_s76
if [ "${CHECK:-1}" = 1 ] && ! [ -e $C/report.json -a -e $O/logs/check16.txt ]; then
    rm -rf $C
    { python $O/train306.py $BANK $C 2000 2000 --content-units 16 --seed 76 > $O/logs/check16.log 2>&1
      python - $C/report.json $D/runs/${P}_c16_20k_a100_s76/report.json > $O/logs/check16.txt 2>&1 << 'PY'
import json, sys
a, b = (json.load(open(f))["history"][:2] for f in sys.argv[1:])
print("trainer check on this GPU, 16 units, seed 76, first 2,000 steps:", "the same as stage 136's run, digit for digit" if a == b else "DIFFERS")
for x, y in zip(a, b): print(x["step"], x["loss"], y["loss"])
PY
      cat $O/logs/check16.txt; }
fi
pids=()
for seed in "$@"; do
    n=${P}_c${units}_60k_a100_s$seed
    HEADER="$(date '+%F %T') $n on $(hostname) ($gpu): stage 306, train306.py 7b8b456a1a04" bash $D/stage301/run_resumable.sh $D/logs/$n.log $D/runs/$n $O/aside -- \
        python $O/train306.py $BANK $D/runs/$n $STEPS $EVERY --content-units $units --seed $seed --flat $FLAT --keep $KEEP --resume-every $SAVE $EXTRA &
    pids+=($!)
done
bad=0
for p in "${pids[@]}"; do wait $p || bad=1; done
for seed in "$@"; do grep -qx DONE $D/logs/${P}_c${units}_60k_a100_s$seed.log || { echo "seed $seed did not finish"; bad=1; }; done
[ $bad = 0 ] || { echo "$(date '+%F %T') not every run finished"; exit 1; }
echo "$(date '+%F %T') all runs trained; writing the test people's codes"
for seed in "$@"; do for at in end $KEEP; do
    n=${P}_c${units}_60k_a100_s$seed; r=$D/runs/$n; [ $at = end ] || r=$r/step_$at
    o=$O/bundles/c${units}_${at}_s$seed
    [ -s $o.npz ] || { python $D/causal_bundle.py $r $o.part.npz > $O/logs/bundle_c${units}_${at}_s$seed.log 2>&1 && mv $o.part.npz $o.npz; } || { echo "codes of seed $seed at $at failed"; bad=1; }
done; done
[ $bad = 0 ] || exit 1
echo DONE > $O/DONE_c$units
echo "$(date '+%F %T') stage 306, $units units: DONE"
