#!/bin/bash
# Stage 193: waits for the four export jobs (polls every 3 minutes). A job is done when it leaves adni/stage193/DONE_RUN;
# failed when its wrapper log shows a traceback or a refusal, or Run:ai says it ended without the marker, or answers
# "not found" three times in a row (a new job says it too at first). With all four done it submits the CPU scoring job,
# burden-s193-score (covered by the user's OK for the stage), waits for its DONE line, copies back score.json and the
# logs, each first checked on the cluster for anything shaped like an ADNI subject ID, and reads the rules on the PC.
# Stage 189's watcher.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage193
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
declare -A RUN=([u42]=adni_n4_96_uniform_predict1_c20_20k_j3_s42 [u1]=adni_n4_96_uniform_predict1_c20_20k_j3_s1
    [u2]=adni_n4_96_uniform_predict1_c20_20k_j3_s2 [r42]=adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42)
JOBS="u42 u1 u2 r42"
declare -A gone state
for j in $JOBS; do gone[$j]=0; state[$j]=running; done
while true; do
    pending=0
    for j in $JOBS; do
        [ "${state[$j]}" = running ] || continue
        run=${RUN[$j]}
        if remote "test -f $R/adni/stage193/DONE_$run"; then
            state[$j]=done; echo "$(date '+%F %H:%M') export $j done"; continue
        fi
        bad=$(remote "grep -c -E 'Traceback|missing|refusing|unsupported' $R/adni/logs/stage193_export_$run.log 2> /dev/null")
        if [ "${bad:-0}" -gt 0 ] 2> /dev/null; then state[$j]=failed; echo "$(date '+%F %H:%M') export $j failed"; continue; fi
        phase=$(phase_of "burden-s193-export-$j")
        case "$phase" in
            Succeeded|Completed|Failed|Error)
                sleep 60
                if remote "test -f $R/adni/stage193/DONE_$run"; then state[$j]=done; else state[$j]=failed; fi
                echo "$(date '+%F %H:%M') export $j: Run:ai $phase, ${state[$j]}" ;;
            NotFound)
                gone[$j]=$((gone[$j] + 1))
                if [ "${gone[$j]}" -ge 3 ]; then state[$j]=failed; echo "$(date '+%F %H:%M') export $j: not found 3 times"; fi ;;
            *) gone[$j]=0 ;;
        esac
        [ "${state[$j]}" = running ] && pending=$((pending + 1))
    done
    n=$(remote "ls $R/adni/stage193/exports 2> /dev/null | wc -l")
    echo "$(date '+%F %H:%M') exports: $pending jobs running; ${n:-0} of 40 files"
    [ "$pending" -eq 0 ] && break
    sleep 180
done
for j in $JOBS; do
    if [ "${state[$j]}" != done ]; then echo "$(date '+%F %H:%M') export $j ${state[$j]}: not scoring (gate T needs all U exports)"; exit 1; fi
done
cmd="cd $REPO && bash $D/stage193/job_s193_score.sh > $D/adni/logs/stage193_score.log 2>&1"
remote "runai training standard submit burden-s193-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" \
    || { echo "$(date '+%F %H:%M') could not submit burden-s193-score"; exit 1; }
echo "$(date '+%F %H:%M') submitted burden-s193-score"
gone=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage193_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage193_score.log $R/adni/stage193/logs/score.log 2> /dev/null \
        | grep -c -E 'Traceback|holds a subject ID'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s193-score)
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
done
mkdir -p "$OUT/logs"
files=$(remote "cd $R && ls adni/stage193/score.json adni/logs/stage193_*.log adni/stage193/logs/*.log 2> /dev/null")
for f in $files; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    dest=$OUT/logs/
    case "$f" in *score.json) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"memorisation"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" "$OUT/curve.py" rules \
        "$OUT/score.json" --s187 "$D/causal/stage187/score.json" --s189 "$D/causal/stage189/score.json" \
        --summary "$OUT/rules.txt"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s193.sh done"
