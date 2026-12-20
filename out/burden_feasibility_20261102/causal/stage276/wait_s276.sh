#!/bin/bash
# Watch nine GPU runs. Submit one scoring job. Collect two aggregate files and read the rules.
# Stage 274's wait_s274.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage276
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
ARMS="A2 R1 A1"
declare -A RUN=([A2]=adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo
    [R1]=adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly
    [A1]=adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo)
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
# Run:ai's phase, read as Running whenever a pod of the job runs: on 19 Dec it reported "Failed" for 11 jobs while each
# one's single pod trained on. The loops also want a terminal phase three polls in a row.
phase_of() {
    local out
    out=$(remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{p=\$2} /Running Pods:/{r=\$3} /workload not found/{p=\"NotFound\"} END{print p, r}'")
    case "${out#* }" in [1-9]*) echo Running ;; *) echo "${out%% *}" ;; esac
}
JOBS=""
for arm in $ARMS; do for s in 42 1 2; do JOBS="$JOBS ${arm}_$s"; done; done
declare -A gone state
for j in $JOBS; do gone[$j]=0; state[$j]=running; done
done_file() { echo "$R/adni/stage276/DONE_${1%_*}_s${1#*_}"; }
job_name() { local arm=${1%_*}; echo "burden-s276-${arm,,}-s${1#*_}"; }
while true; do
    pending=0
    for j in $JOBS; do
        [ "${state[$j]}" = running ] || continue
        arm=${j%_*}; seed=${j#*_}
        if remote "test -f $(done_file $j)"; then state[$j]=done; echo "$(date '+%F %H:%M') $j done"; continue; fi
        # Only failures a retry repeats end a seed here; a crash in training is retried by Run:ai and resumes after the
        # last checkpoint (the log is appended), so it ends only when Run:ai stops the job.
        bad=$(remote "grep -a -c -E 'missing export|REFUSED|does not name|no fifth|no scan-only' \
            $R/adni/logs/stage276_${arm}_s$seed.log 2> /dev/null")
        if [ "${bad:-0}" -gt 0 ] 2> /dev/null; then state[$j]=failed; echo "$(date '+%F %H:%M') $j failed"; continue; fi
        phase=$(phase_of "$(job_name $j)")
        case "$phase" in
            Succeeded|Completed|Failed|Error|NotFound)
                gone[$j]=$((gone[$j] + 1))
                if [ "${gone[$j]}" -ge 3 ]; then
                    sleep 60
                    if remote "test -f $(done_file $j)"; then state[$j]=done; else state[$j]=failed; fi
                    echo "$(date '+%F %H:%M') $j: Run:ai $phase with no pod running, 3 polls in a row: ${state[$j]}"
                else
                    echo "$(date '+%F %H:%M') $j: Run:ai $phase with no pod running (poll ${gone[$j]} of 3)"
                fi ;;
            *) gone[$j]=0 ;;
        esac
        [ "${state[$j]}" = running ] && pending=$((pending + 1))
    done
    steps=""
    for arm in $ARMS; do
        last=$(remote "for s in 42 1 2; do f=$R/adni/logs/${RUN[$arm]}_s\$s.log; \
            [ -f \$f ] && grep -aE '^step +[0-9]+ ' \$f | grep -av rebuilt | tail -n 1 | awk '{print \$2}' || echo -; \
            done; cat $R/adni/logs/${RUN[$arm]}_s*.log 2> /dev/null | grep -ac '^resumed after step'" \
            | tr '\n' ' ')
        steps="$steps $arm: $last|"
    done
    echo "$(date '+%F %H:%M') training: $pending running; last steps (s42 s1 s2, resumes) $steps"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
readable=0
for arm in $ARMS; do
    n=0
    for s in 42 1 2; do [ "${state[${arm}_$s]}" = done ] && n=$((n + 1)); done
    echo "$(date '+%F %H:%M') arm $arm: $n seeds done$([ "$n" -ge 2 ] || echo ' (gate T fails for this arm)')"
    [ "$n" -ge 2 ] && readable=$((readable + 1))
done
if [ "$readable" -lt 1 ]; then echo "$(date '+%F %H:%M') no arm has two seeds; not scoring"; exit 1; fi
if remote "runai training standard list --project nglazman | grep -q burden-s276-score"; then
    echo 'Scoring job already exists. No new submission.'
    exit 1
fi
cmd="cd $REPO && bash $D/stage276/job_s276_score.sh > $D/adni/logs/stage276_score.log 2>&1"
tries=0
until remote "runai training standard submit burden-s276-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
    tries=$((tries + 1))
    listed=$(remote "runai training standard list --project nglazman 2>&1")
    if grep -q 'burden-s276-score' <<< "$listed"; then break; fi
    [ "$tries" -ge 72 ] && { echo "$(date '+%F %H:%M') could not submit burden-s276-score in 12 hours"; exit 1; }
    echo "$(date '+%F %H:%M') could not submit burden-s276-score (is runai logged in?); retrying in 10 minutes"
    sleep 600
done
echo "$(date '+%F %H:%M') submitted burden-s276-score"
lost=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage276_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage276_score.log $R/adni/stage276/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|holds a subject ID|^missing|did not finish'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s276-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
set -e
remote "grep -q 'stage 276 scoring DONE' $R/adni/logs/stage276_score.log"
for name in score.json finals.txt; do
    f="$R/adni/stage276/$name"
    digest=$(remote "test -s $f && ! grep -aEq '[0-9]{3}_S_[0-9]{3,5}' $f && sha256sum $f")
    scp -q -o BatchMode=yes "$HOST:$f" "$OUT/$name"
    test "${digest%% *}" = "$(sha256sum "$OUT/$name" | cut -d' ' -f1)"
done
PYTHONPATH=$OUT:$D/causal/stage260:$D/causal/stage222:$D/causal/stage251:$D:out/regional_pilot_20261028/shim:. \
    "$PY" "$OUT/score276.py" rules "$OUT/score.json" --finals "$OUT/finals.txt" --recorded "$OUT/recorded.json" \
    --summary "$OUT/rules.txt" --json "$OUT/rules.json"
echo "$(date '+%F %H:%M') wait_s276.sh done"
