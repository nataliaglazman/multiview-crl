#!/bin/bash
# Stage 326: writes the trained and the untrained code of this PC's finished runs (stage 277's bundle277.py, unchanged) into
# causal/stage326/bundles/. What is there is kept.    bash causal/stage326/bundle326.sh PATTERN     (a part of the runs' names)
set -uo pipefail
cd /home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
S=$D/causal/stage326
PY=$HOME/miniconda3/envs/monai_env/bin/python
PATTERN=${1:?usage: bundle326.sh PATTERN}
export PYTHONPATH=$D/causal/stage267:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
[ "$(sha256sum $D/causal/stage277/bundle277.py | cut -c1-12)" = 5d61926d4a48 ] || { echo "bundle277.py changed"; exit 1; }
mkdir -p $S/bundles
bad=0
for log in "$D"/logs/*"$PATTERN"*.log; do
    n=$(basename "$log" .log)
    head -n 1 "$log" | grep -qa "stage 326 " && grep -qax DONE "$log" && [ -s "$D/runs/$n/report.json" ] || { echo "not finished: $n"; bad=1; continue; }
    for flag in "" --untrained; do
        out=$S/bundles/$n${flag:+.floor}.npz
        [ -s "$out" ] && continue
        if "$PY" $D/causal/stage277/bundle277.py "$D/runs/$n" "$out.part.npz" $flag > "$S/logs/bundle_last.log" 2>&1; then mv "$out.part.npz" "$out"
        else echo "FAILED $n $flag: $(tail -n 1 "$S/logs/bundle_last.log")"; bad=1; fi
    done
done
echo "$(date '+%F %T') $(ls $S/bundles | grep -c -- "$PATTERN") codes for $PATTERN"
exit $bad
