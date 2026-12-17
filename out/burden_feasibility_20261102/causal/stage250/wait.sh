#!/bin/bash
# Stage 250 (rules in causal/stage250/NOTES.md): waits for one step, polling every 10 minutes.
#   bash causal/stage250/wait.sh bank     until the bank job's log ends in READY or FAILED; prints gates G1-G4. Read them
#                                         before step 2 (submit.sh train).
#   bash causal/stage250/wait.sh train    until the ten runs log DONE; then copies them, their logs and the two job logs
#                                         back (the names are new on both machines; submit.sh checked) and starts score.sh.
# It stops on a traceback, or when no log has changed for QUIET minutes (default 90; a rebuild of the code batches
# encodes 20,000 subjects). Run:ai's phase is only printed: it can say Failed for a running job (2 Dec, burden-s106).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
STEP=${1:-}
D=out/burden_feasibility_20261102
S=$D/causal/stage250
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
NEW=bank_causal_nofield_fixedpos_n20k
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
SEEDS="6 7 8 9 10 11 12 13 14 15"
QUIET=${QUIET:-90}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase() { remote "runai training standard describe $1 --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'"; }
mkdir -p "$S/logs"
if [ "$STEP" = bank ]; then
    while true; do
        last=$(remote "tail -1 $R/logs/stage250_bank.log 2> /dev/null")
        echo "$(date +%H:%M) bank job phase $(phase burden-s250-bank); ${last:-no log yet}"
        grep -qE 'stage 250 bank (READY|FAILED)' <<< "$last" && break
        sleep "${EVERY:-600}"
    done
    scp -q -o BatchMode=yes "$HOST:$R/logs/stage250_bank.log" "$S/logs/"
    scp -q -o BatchMode=yes "$HOST:$R/$NEW/gates.json" "$HOST:$R/$NEW/READY.json" "$S/logs/" 2> /dev/null
    grep -E ' G[1-4] |BANK|READY|FAILED' "$S/logs/stage250_bank.log" | cut -c1-400
    exit 0
fi
[ "$STEP" = train ] || { echo "usage: wait.sh bank|train"; exit 1; }
while true; do
    done_n=$(remote "cd $R/logs && for s in $SEEDS; do tail -1 ${P}_s\$s.log 2> /dev/null; echo; done" | grep -cx DONE)
    errors=$(remote "cat $R/logs/${P}_s*.log 2> /dev/null | grep -c Traceback")
    started=$(remote "ls $R/logs/${P}_s*.log 2> /dev/null | wc -l")
    fresh=$(remote "find $R/logs -name '${P}_s*.log' -mmin -$QUIET 2> /dev/null | head -1")
    step=$(remote "grep -h '^step' $R/logs/${P}_s6.log 2> /dev/null | tail -1 | cut -c1-60")
    echo "$(date +%H:%M) $done_n of 10 DONE; ${errors:-0} tracebacks; phases $(phase burden-s250-a) $(phase burden-s250-b);" \
        "s6: ${step:-no step yet}"
    [ "$done_n" = 10 ] && break
    [ "${errors:-0}" -gt 0 ] && { echo "a run raised a traceback"; break; }
    [ "${started:-0}" -gt 0 ] && [ -z "$fresh" ] && { echo "no run log changed for $QUIET minutes"; break; }
    sleep "${EVERY:-600}"
done
for s in $SEEDS; do
    n=${P}_s$s
    if remote "grep -qx DONE $R/logs/$n.log"; then
        [ -e "$D/runs/$n" ] || scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/"
    else
        echo "s$s did not finish"
    fi
    scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/" 2> /dev/null
done
scp -q -o BatchMode=yes "$HOST:$R/logs/stage250_a.log" "$HOST:$R/logs/stage250_b.log" "$S/logs/" 2> /dev/null
back=$(ls -d "$D"/runs/${P}_s* 2> /dev/null | wc -l)
echo "$(date +%H:%M) copied: $back runs"
if [ "$back" = 10 ]; then
    bash "$S/score.sh"
else
    echo "not scoring: rule R needs all ten seeds (run the missing ones once more)"
fi
