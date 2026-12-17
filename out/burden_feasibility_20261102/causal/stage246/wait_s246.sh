#!/bin/bash
# Stage 246 watcher.
#   train (started by submit_s246.sh): waits for the three training jobs (each done, failed or gone; a job on an
#     excluded node is reported) and says how many seeds are done. It submits nothing.
#   score (run by hand, only after the user's OK to score): submits the CPU scoring job (burden-s246-score, not on
#     h1-h3; retrying for up to 12 hours if Run:ai refuses, e.g. a lapsed login), waits for it, copies back the
#     aggregates (each checked for anything shaped like a subject ID) and reads the rules again on the PC.
#   bash out/burden_feasibility_20261102/causal/stage246/wait_s246.sh train|score
# Stage 233's wait_s233.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage246
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
MODE=${1:-train}
SEEDS="42 1 2"
RUN=adni_n4_96_codebatch_predict1_c20_50k_j3_amigo_s
IDS='[0-9]{3}_S_[0-9]{3,5}|sub-[A-Za-z0-9]|ses-[A-Za-z0-9]|I[0-9]{5,}'
say() { echo "$(date '+%F %H:%M') $*"; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
node_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1" \
        | sed -n 's/.*Pod bound successfully to node \([^ ]*\).*/\1/p' | tail -n 1
}
done_seeds() { local n=0 s; for s in $SEEDS; do remote "test -f $R/adni/stage246/DONE_B_s$s" && n=$((n + 1)); done; echo $n; }

case "$MODE" in
train)
    declare -A gone state node
    for s in $SEEDS; do gone[$s]=0; state[$s]=running; node[$s]=""; done
    while true; do
        pending=0
        for s in $SEEDS; do
            [ "${state[$s]}" = running ] || continue
            job=burden-s246-b-s$s
            now=$(node_of "$job")
            if [ -n "$now" ] && [ "$now" != "${node[$s]}" ]; then
                node[$s]=$now
                say "$job runs on $now"
                case "$now" in h1|h2|h3|dgxa100-*) say "$job is on $now, which is excluded: it should be stopped" ;; esac
            fi
            if remote "test -f $R/adni/stage246/DONE_B_s$s"; then state[$s]=done; say "B_$s done"; continue; fi
            failed=$(remote "grep -h 'stage 246 train s$s FAILED' $R/adni/logs/stage246_B_s$s.log 2> /dev/null | tail -n 1")
            if [ -n "$failed" ]; then state[$s]=failed; say "B_$s failed: ${failed:0:160}"; continue; fi
            phase=$(phase_of "$job")
            case "$phase" in
                Succeeded|Completed|Failed|Error)
                    sleep 60
                    if remote "test -f $R/adni/stage246/DONE_B_s$s"; then state[$s]=done; else state[$s]=failed; fi
                    say "B_$s: Run:ai $phase, ${state[$s]}" ;;
                NotFound)
                    gone[$s]=$((gone[$s] + 1))
                    if [ "${gone[$s]}" -ge 3 ]; then state[$s]=failed; say "B_$s: not found 3 times"; fi ;;
                *) gone[$s]=0 ;;
            esac
            [ "${state[$s]}" = running ] && pending=$((pending + 1))
        done
        last=$(remote "for s in $SEEDS; do f=$R/adni/logs/$RUN\$s.log; \
            [ -f \$f ] && grep -E '^step +[0-9]+ ' \$f | grep -v rebuilt | tail -n 1 | awk '{print \$2}' || echo -; done" \
            | tr '\n' ' ')
        say "training: $pending running; last steps (s42 s1 s2) $last"
        [ "$pending" -eq 0 ] && break
        sleep 600
    done
    say "B: $(done_seeds) seeds done. Scoring waits for the user's OK: bash $OUT/wait_s246.sh score"
    ;;
score)
    n=$(done_seeds)
    if [ "$n" -lt 2 ]; then say "$n B seeds done: gate T fails; not scoring"; exit 1; fi
    if remote "runai training standard list --project nglazman 2>&1" | grep -q 'burden-s246-score'; then
        say "a burden-s246-score job already exists"; exit 1
    fi
    remote "test -f $R/stage246/job_s246_score.sh" || { say "the cluster has no stage246/job_s246_score.sh"; exit 1; }
    cmd="cd $REPO && bash $D/stage246/job_s246_score.sh >> $D/adni/logs/stage246_score.log 2>&1"
    tries=0
    until remote "runai training standard submit burden-s246-score --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node h1 --exclude-node h2 --exclude-node h3 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
        tries=$((tries + 1))
        if remote "runai training standard list --project nglazman 2>&1" | grep -q 'burden-s246-score'; then break; fi
        [ "$tries" -ge 72 ] && { say "could not submit burden-s246-score in 12 hours"; exit 1; }
        say "could not submit burden-s246-score (is runai logged in?); retrying in 10 minutes"
        sleep 600
    done
    say "submitted burden-s246-score"
    gone=0
    while true; do
        sleep 120
        now=$(node_of burden-s246-score)
        case "$now" in h1|h2|h3) say "burden-s246-score is on $now, which is excluded: it should be stopped" ;; esac
        last=$(remote "tail -n 1 $R/adni/logs/stage246_score.log 2> /dev/null")
        say "$(grep -vE "$IDS" <<< "${last:0:120}")"
        case "$last" in *"stage 246 scoring DONE"*|*"stage 246 scoring FAILED"*) break ;; esac
        phase=$(phase_of burden-s246-score)
        case "$phase" in
            Succeeded|Failed|Completed|Error) say "Run:ai: $phase"; sleep 60; break ;;
            NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { say "not found 3 times"; break; } ;;
            *) gone=0 ;;
        esac
    done
    mkdir -p "$OUT/logs"
    files=$(remote "cd $R && ls adni/stage246/score.json adni/stage246/finals.txt adni/stage246/rules.txt \
        adni/stage246/rules.json adni/stage246/extra/gates.json adni/stage246/extra/bank_counts.json \
        adni/logs/stage246_score.log adni/stage246/logs/score.log adni/stage246/logs/rules.log 2> /dev/null")
    for f in $files; do
        n=$(remote "test -f $R/$f && { grep -c -E '$IDS' $R/$f || true; } || echo missing")
        dest=$OUT/logs/
        case "$f" in *.json|*finals.txt|*rules.txt) dest=$OUT/ ;; esac
        if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && say "copied $f";
        else say "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
    done
    if [ -f "$OUT/score.json" ] && [ -f "$OUT/gates.json" ]; then
        PYTHONPATH=$OUT:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" "$OUT/score246.py" rules \
            "$OUT/score.json" --gates "$OUT/gates.json" --counts "$OUT/bank_counts.json" --finals "$OUT/finals.txt" \
            --summary "$OUT/rules_pc.txt" > /dev/null
        if cmp -s "$OUT/rules.txt" "$OUT/rules_pc.txt"; then say "the PC reads the same rules (rules.txt)";
        else say "the PC's rules_pc.txt differs from the cluster's rules.txt"; fi
    else
        say "score.json or gates.json is missing: the rules are not read on the PC"
    fi
    ;;
*)
    say "unknown mode '$MODE' (train or score)"; exit 1 ;;
esac
say "wait_s246.sh $MODE done"
