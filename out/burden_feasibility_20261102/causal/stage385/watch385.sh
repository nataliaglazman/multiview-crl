#!/bin/bash
# Stage 385: waits for the cluster job's DONE, copies the five runs and logs here (checksums compared, nothing overwritten), encodes the new people and scores once.
# Start: setsid nohup bash watch385.sh > logs/watch.log 2>&1 &     No score is read before all five runs are done and copied.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102 T=out/burden_feasibility_20261102/causal/stage385 HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
P=ssl_ae_recon_jit2rot3_restail_t104_causal_nofield_fixedpos_c10_20k_a100_s PY=$HOME/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:$D/causal/stage123:out/regional_pilot_20261028/shim:. PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
say() { echo "$(date -u '+%F %T') UTC $*"; }
stop() { say "STOP: $1"; echo "$1" > $T/WATCH_STOPPED; exit 1; }
remote() { ssh -n -o BatchMode=yes -o ConnectTimeout=30 $HOST "$@"; }
[ "$(sha256sum $T/score385.py | cut -c1-12)" = "51de0f265ca6" ] || stop "score385.py is not the tested one"
[ ! -e $T/RESULT.txt ] && [ ! -e $T/codes ] || stop "a result or codes folder already exists"
for i in $(seq 1 480); do
    [ "$(remote "cat $R/stage385/DONE 2>/dev/null")" = DONE ] && break
    [ $((i % 10)) = 1 ] && say "waiting; last lines: $(remote "for s in 66 67 68 69 70; do tail -1 $R/logs/$P\$s.log | cut -c1-40; done" | tr '\n' ';')"
    [ $i = 480 ] && stop "no DONE after 24 hours"
    sleep 180
done
say "all five runs are done"
for s in 66 67 68 69 70; do
    for f in "runs/$P$s/model.pt" "runs/$P$s/report.json" "logs/$P$s.log"; do
        mkdir -p "$D/$(dirname "$f")"; [ ! -e "$D/$f" ] || stop "$f already exists here"
        for try in 1 2 3 4; do scp -q -o BatchMode=yes "$HOST:$R/$f" "$D/$f" && break; sleep 30; done
        [ "$(sha256sum "$D/$f" | cut -c1-64)" = "$(remote "sha256sum $R/$f" | cut -c1-64)" ] || stop "$f copied wrongly"
    done
    grep -qx DONE "$D/logs/$P$s.log" || stop "seed $s has no DONE line"
done
say "copied, checksums equal"
$PY -X faulthandler $T/score385.py encode $D/bank_causal_nofield_fixedpos_s385new $T/codes || stop "encoding failed"
$PY -X faulthandler $T/score385.py score $T/codes 6 || stop "scoring failed"
cp -n $T/codes/RESULT.txt $T/codes/result.json $T/ && say "FINISHED: $T/RESULT.txt"
