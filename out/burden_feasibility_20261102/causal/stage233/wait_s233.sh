#!/bin/bash
# Stage 233 watcher, started by submit_s233.sh: waits for the three training jobs (each done, failed or gone), submits
# the CPU scoring job (burden-s233-score; retrying for up to 12 hours if Run:ai refuses, e.g. a lapsed login), copies
# back the aggregates (checked for subject IDs) and reads the rules into causal/stage233/rules.txt. Stage 228's
# wait_s228.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage233
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
SEEDS="42 1 2"
declare -A gone state
for s in $SEEDS; do gone[$s]=0; state[$s]=running; done
while true; do
    pending=0
    for s in $SEEDS; do
        [ "${state[$s]}" = running ] || continue
        if remote "test -f $R/adni/stage233/DONE_H_s$s"; then state[$s]=done; echo "$(date '+%F %H:%M') H_$s done"; continue; fi
        bad=$(remote "grep -c -E 'Traceback|did not finish|missing export|unsupported|is not the drawn half|does not name|did not recompute' \
            $R/adni/logs/stage233_H_s$s.log 2> /dev/null")
        if [ "${bad:-0}" -gt 0 ] 2> /dev/null; then state[$s]=failed; echo "$(date '+%F %H:%M') H_$s failed"; continue; fi
        phase=$(phase_of "burden-s233-h-s$s")
        case "$phase" in
            Succeeded|Completed|Failed|Error)
                sleep 60
                if remote "test -f $R/adni/stage233/DONE_H_s$s"; then state[$s]=done; else state[$s]=failed; fi
                echo "$(date '+%F %H:%M') H_$s: Run:ai $phase, ${state[$s]}" ;;
            NotFound)
                gone[$s]=$((gone[$s] + 1))
                if [ "${gone[$s]}" -ge 3 ]; then state[$s]=failed; echo "$(date '+%F %H:%M') H_$s: not found 3 times"; fi ;;
            *) gone[$s]=0 ;;
        esac
        [ "${state[$s]}" = running ] && pending=$((pending + 1))
    done
    last=$(remote "for s in $SEEDS; do f=$R/adni/logs/adni_n4_96_codebatch_predict1_c20_20k_j3_half_s\$s.log; \
        [ -f \$f ] && grep -E '^step +[0-9]+ ' \$f | grep -v rebuilt | tail -n 1 | awk '{print \$2}' || echo -; done" \
        | tr '\n' ' ')
    echo "$(date '+%F %H:%M') training: $pending running; last steps (s42 s1 s2) $last"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
n=0
for s in $SEEDS; do [ "${state[$s]}" = done ] && n=$((n + 1)); done
echo "$(date '+%F %H:%M') H: $n seeds done"
if [ "$n" -lt 2 ]; then echo "$(date '+%F %H:%M') fewer than two H seeds: gate T fails; not scoring"; exit 1; fi
cmd="cd $REPO && bash $D/stage233/job_s233_score.sh > $D/adni/logs/stage233_score.log 2>&1"
tries=0
until remote "runai training standard submit burden-s233-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
    tries=$((tries + 1))
    if remote "runai training standard list --project nglazman 2>&1" | grep -q 'burden-s233-score'; then break; fi
    [ "$tries" -ge 72 ] && { echo "$(date '+%F %H:%M') could not submit burden-s233-score in 12 hours"; exit 1; }
    echo "$(date '+%F %H:%M') could not submit burden-s233-score (is runai logged in?); retrying in 10 minutes"
    sleep 600
done
echo "$(date '+%F %H:%M') submitted burden-s233-score"
gone=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage233_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage233_score.log $R/adni/stage233/logs/score.log 2> /dev/null \
        | grep -c -E 'Traceback|holds a subject ID|^missing|no export found|did not finish'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s233-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
done
mkdir -p "$OUT/logs"
files=$(remote "cd $R && ls adni/stage233/score.json adni/stage233/finals.txt adni/logs/stage233_*.log \
    adni/stage233/logs/*.log 2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"makeup"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D:out/regional_pilot_20261028/shim:. "$PY" "$OUT/score233.py" rules "$OUT/score.json" \
        --sim219 "$D/causal/stage219/sim.json" --finals "$OUT/finals.txt" --summary "$OUT/rules.txt"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s233.sh done"
