#!/bin/bash
# Stage 265 watcher, started by submit_s265.sh: waits for the twelve training jobs (each done, failed or gone), submits
# the CPU scoring job (burden-s265-score; retrying for up to 12 hours if Run:ai refuses, e.g. a lapsed login), copies
# back the aggregates (checked for subject IDs) and reads the rules into causal/stage265/rules.txt. Stage 251's
# wait_s251.sh, adapted. A job counts as gone only after "not found" three polls in a row (Run:ai's describe says it
# for new jobs too); NUL bytes in Run:ai logs are dropped before grep.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage265
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
declare -A RUN=([T]=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tail [Tr]=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tailrun
    [P]=adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc [TP]=adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc_tail)
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
JOBS=""
for arm in T Tr P TP; do for s in 42 1 2; do JOBS="$JOBS ${arm}_$s"; done; done
declare -A gone state
for j in $JOBS; do gone[$j]=0; state[$j]=running; done
done_file() { echo "$R/adni/stage265/DONE_${1%_*}_s${1#*_}"; }
job_name() { local arm=${1%_*}; echo "burden-s265-${arm,,}-s${1#*_}"; }
while true; do
    pending=0
    for j in $JOBS; do
        [ "${state[$j]}" = running ] || continue
        arm=${j%_*}; seed=${j#*_}
        if remote "test -f $(done_file $j)"; then state[$j]=done; echo "$(date '+%F %H:%M') $j done"; continue; fi
        bad=$(remote "tr -d '\\000' < $R/adni/logs/stage265_${arm}_s$seed.log 2> /dev/null \
            | grep -c -E 'Traceback|did not finish|missing export|REFUSED'")
        if [ "${bad:-0}" -gt 0 ] 2> /dev/null; then state[$j]=failed; echo "$(date '+%F %H:%M') $j failed"; continue; fi
        phase=$(phase_of "$(job_name $j)")
        case "$phase" in
            Succeeded|Completed|Failed|Error)
                sleep 60
                if remote "test -f $(done_file $j)"; then state[$j]=done; else state[$j]=failed; fi
                echo "$(date '+%F %H:%M') $j: Run:ai $phase, ${state[$j]}" ;;
            NotFound)
                gone[$j]=$((gone[$j] + 1))
                if [ "${gone[$j]}" -ge 3 ]; then state[$j]=failed; echo "$(date '+%F %H:%M') $j: not found 3 times"; fi ;;
            *) gone[$j]=0 ;;
        esac
        [ "${state[$j]}" = running ] && pending=$((pending + 1))
    done
    steps=""
    for arm in T Tr P TP; do
        last=$(remote "for s in 42 1 2; do f=$R/adni/logs/${RUN[$arm]}_s\$s.log; \
            [ -f \$f ] && tr -d '\\000' < \$f | grep -aE '^step +[0-9]+ ' | grep -av rebuilt | tail -n 1 | awk '{print \$2}' \
            || echo -; done" | tr '\n' ' ')
        steps="$steps $arm: $last|"
    done
    echo "$(date '+%F %H:%M') training: $pending running; last steps (s42 s1 s2) $steps"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
readable=1
for arm in T Tr P TP; do
    n=0
    for s in 42 1 2; do [ "${state[${arm}_$s]}" = done ] && n=$((n + 1)); done
    echo "$(date '+%F %H:%M') arm $arm: $n seeds done"
    [ "$n" -ge 2 ] || readable=0
done
if [ "$readable" -eq 0 ]; then echo "$(date '+%F %H:%M') an arm has fewer than two seeds: gate T fails; not scoring"; exit 1; fi
cmd="cd $REPO && bash $D/stage265/job_s265_score.sh > $D/adni/logs/stage265_score.log 2>&1"
tries=0
until remote "runai training standard submit burden-s265-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
    tries=$((tries + 1))
    listed=$(remote "runai training standard list --project nglazman 2>&1")
    if grep -q 'burden-s265-score' <<< "$listed"; then break; fi
    [ "$tries" -ge 72 ] && { echo "$(date '+%F %H:%M') could not submit burden-s265-score in 12 hours"; exit 1; }
    echo "$(date '+%F %H:%M') could not submit burden-s265-score (is runai logged in?); retrying in 10 minutes"
    sleep 600
done
echo "$(date '+%F %H:%M') submitted burden-s265-score"
lost=0
while true; do
    sleep 120
    last=$(remote "tr -d '\\000' < $R/adni/logs/stage265_score.log 2> /dev/null | tail -n 1")
    errors=$(remote "cat $R/adni/logs/stage265_score.log $R/adni/stage265/logs/score.log 2> /dev/null | tr -d '\\000' \
        | grep -c -E 'Traceback|holds a subject ID|^missing|did not finish'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s265-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) lost=$((lost + 1)); [ "$lost" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs" "$OUT/tailshare"
files=$(remote "cd $R && ls adni/stage265/score.json adni/stage265/finals.txt adni/logs/stage265_*.log \
    adni/stage265/logs/*.log adni/stage265/tailshare/*.json 2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt) dest=$OUT/ ;; *tailshare/*) dest=$OUT/tailshare/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"anatomy"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage260:$D/causal/stage251:$D/causal/stage222:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. \
        "$PY" "$OUT/score265.py" rules "$OUT/score.json" --finals "$OUT/finals.txt" --tailshare "$OUT/tailshare" \
        --summary "$OUT/rules.txt"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s265.sh done"
