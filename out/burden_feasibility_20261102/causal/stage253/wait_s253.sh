#!/bin/bash
# Stage 253 watcher, started by submit_s253.sh. The user's OK to submit covered training and scoring (NOTES.md, "Runs
# as"), so it goes from one to the other:
#   train (the default): waits for the three training jobs (each done, failed or gone; a job on an excluded node is
#     reported), then scores if at least two seeds are done (gate T), else stops.
#   score (to restart the watcher after training): submits the CPU scoring job (burden-s253-score, not on h1-h3;
#     retrying for up to 12 hours if Run:ai refuses, e.g. a lapsed login), waits for it, copies back the aggregates
#     (each checked for anything shaped like a subject ID) and reads the rules again on the PC.
#   bash out/burden_feasibility_20261102/causal/stage253/wait_s253.sh [train|score]
# Stage 246's wait_s246.sh, with stage 233's step from training to scoring.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage253
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
MODE=${1:-train}
SEEDS="42 1 2"
RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_regauge_s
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
done_seeds() { local n=0 s; for s in $SEEDS; do remote "test -f $R/adni/stage253/DONE_G_s$s" && n=$((n + 1)); done; echo $n; }

train() {
    declare -A gone state node
    for s in $SEEDS; do gone[$s]=0; state[$s]=running; node[$s]=""; done
    while true; do
        pending=0
        for s in $SEEDS; do
            [ "${state[$s]}" = running ] || continue
            job=burden-s253-g-s$s
            now=$(node_of "$job")
            if [ -n "$now" ] && [ "$now" != "${node[$s]}" ]; then
                node[$s]=$now
                say "$job runs on $now"
                case "$now" in h1|h2|h3|dgxa100-*) say "$job is on $now, which is excluded: it should be stopped" ;; esac
            fi
            if remote "test -f $R/adni/stage253/DONE_G_s$s"; then state[$s]=done; say "G_$s done"; continue; fi
            failed=$(remote "grep -h 'stage 253 train s$s FAILED' $R/adni/logs/stage253_G_s$s.log 2> /dev/null | tail -n 1")
            if [ -n "$failed" ]; then state[$s]=failed; say "G_$s failed: ${failed:0:160}"; continue; fi
            phase=$(phase_of "$job")
            case "$phase" in
                Succeeded|Completed|Failed|Error)
                    sleep 60
                    if remote "test -f $R/adni/stage253/DONE_G_s$s"; then state[$s]=done; else state[$s]=failed; fi
                    say "G_$s: Run:ai $phase, ${state[$s]}" ;;
                NotFound)
                    gone[$s]=$((gone[$s] + 1))
                    if [ "${gone[$s]}" -ge 3 ]; then state[$s]=failed; say "G_$s: not found 3 times"; fi ;;
                *) gone[$s]=0 ;;
            esac
            [ "${state[$s]}" = running ] && pending=$((pending + 1))
        done
        last=$(remote "for s in $SEEDS; do f=$R/adni/logs/$RUN\$s.log; \
            [ -f \$f ] && grep -E '^step +[0-9]+ ' \$f | grep -vE 'rebuilt|rebuild gauge' | tail -n 1 | awk '{print \$2}' \
            || echo -; done" | tr '\n' ' ')
        say "training: $pending running; last steps (s42 s1 s2) $last"
        [ "$pending" -eq 0 ] && break
        sleep 600
    done
    say "G: $(done_seeds) seeds done"
}

score() {
    n=$(done_seeds)
    if [ "$n" -lt 2 ]; then say "$n G seeds done: gate T fails; not scoring"; exit 1; fi
    if remote "runai training standard list --project nglazman 2>&1" | grep -q 'burden-s253-score'; then
        say "a burden-s253-score job already exists"; exit 1
    fi
    remote "test -f $R/stage253/job_s253_score.sh" || { say "the cluster has no stage253/job_s253_score.sh"; exit 1; }
    cmd="cd $REPO && bash $D/stage253/job_s253_score.sh >> $D/adni/logs/stage253_score.log 2>&1"
    tries=0
    until remote "runai training standard submit burden-s253-score --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node h1 --exclude-node h2 --exclude-node h3 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""; do
        tries=$((tries + 1))
        if remote "runai training standard list --project nglazman 2>&1" | grep -q 'burden-s253-score'; then break; fi
        [ "$tries" -ge 72 ] && { say "could not submit burden-s253-score in 12 hours"; exit 1; }
        say "could not submit burden-s253-score (is runai logged in?); retrying in 10 minutes"
        sleep 600
    done
    say "submitted burden-s253-score"
    gone=0
    while true; do
        sleep 120
        now=$(node_of burden-s253-score)
        case "$now" in h1|h2|h3) say "burden-s253-score is on $now, which is excluded: it should be stopped" ;; esac
        last=$(remote "tail -n 1 $R/adni/logs/stage253_score.log 2> /dev/null")
        say "$(grep -vE "$IDS" <<< "${last:0:120}")"
        case "$last" in *"stage 253 scoring DONE"*|*"stage 253 scoring FAILED"*) break ;; esac
        phase=$(phase_of burden-s253-score)
        case "$phase" in
            Succeeded|Failed|Completed|Error) say "Run:ai: $phase"; sleep 60; break ;;
            NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { say "not found 3 times"; break; } ;;
            *) gone=0 ;;
        esac
    done
    mkdir -p "$OUT/logs"
    files=$(remote "cd $R && ls adni/stage253/score.json adni/stage253/finals.txt adni/stage253/rules.txt \
        adni/stage253/rules.json adni/logs/stage253_score.log adni/logs/stage253_G_s*.log adni/stage253/logs/*.log \
        2> /dev/null")
    for f in $files; do
        n=$(remote "test -f $R/$f && { grep -c -E '$IDS' $R/$f || true; } || echo missing")
        dest=$OUT/logs/
        case "$f" in *.json|*finals.txt|*rules.txt) dest=$OUT/ ;; esac
        if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && say "copied $f";
        else say "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
    done
    if [ -f "$OUT/score.json" ] && [ -f "$OUT/finals.txt" ]; then
        PYTHONPATH=$OUT:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" "$OUT/score253.py" rules \
            "$OUT/score.json" --finals "$OUT/finals.txt" --summary "$OUT/rules_pc.txt" > /dev/null
        if cmp -s "$OUT/rules.txt" "$OUT/rules_pc.txt"; then say "the PC reads the same rules (rules.txt)";
        else say "the PC's rules_pc.txt differs from the cluster's rules.txt"; fi
    else
        say "score.json or finals.txt is missing: the rules are not read on the PC"
    fi
}

case "$MODE" in
    train) train; score ;;
    score) score ;;
    *) say "unknown mode '$MODE' (train or score)"; exit 1 ;;
esac
say "wait_s253.sh $MODE done"
