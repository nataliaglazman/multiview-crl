#!/bin/bash
# Stage 246, after training (the user, 18 Dec about 07:00, asked "Score step 50,000 and check the early exports when
# training ends?": "Yes, when it ends"). On the PC:
#   1. waits for wait_s246.sh train (PID in $WAITPID) to end, i.e. every training job done, failed or gone;
#   2. runs job_compare246.sh (CPU, not on h1-h3): the end-of-training step-20,000 exports against the early copies;
#   3. if at least two B seeds are done, runs job_s246_score.sh (final mode; job burden-s246-score-final), copies back
#      the aggregates (each checked for anything shaped like a subject ID) and reads the rules again on the PC.
# wait_s246.sh score is not used: its check for an existing job matches burden-s246-score-early.
#   setsid nohup bash out/burden_feasibility_20261102/causal/stage246/final246.sh > .../stage246/pre/final.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage246
P=$(pwd)/$S/pre
WAITPID=2096416
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
O=$A/stage246
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
IMAGE=aicregistry:5000/nglazman:multiview-crl
EXCLUDE="--exclude-node h1 --exclude-node h2 --exclude-node h3"
IDS='[0-9]{3}_S_[0-9]{3,5}|sub-[A-Za-z0-9]|ses-[A-Za-z0-9]|I[0-9]{5,}'
RUN=adni_n4_96_codebatch_predict1_c20_50k_j3_amigo_s
echo $$ > "$P/final.pid"
say() { echo "$(date '+%F %H:%M') $*"; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
die() { say "STOPPED: $*"; exit 1; }
same() { [ "$(sha256sum "$1" | cut -c1-64)" = "$(remote "sha256sum $2 2> /dev/null" | cut -c1-64)" ]; }
state_of() {  # state_of LOG WORD: done | failed: ... | running
    local tail
    tail=$(remote "grep -E '^[0-9-]+ [0-9:]+ stage 246 $2 .*(DONE|FAILED)' $R/logs/$1 $A/logs/$1 2> /dev/null | tail -1")
    case "$tail" in *FAILED*) echo "failed: ${tail##*stage 246 }" ;; *DONE*) echo done ;; *) echo running ;; esac
}
run_job() {  # run_job NAME LOG WORD STEP...: submits (retrying up to 12 h, e.g. a lapsed login), waits for DONE
    local name=$1 log=$2 word=$3 tries=0 node="" gone=0 st phase desc
    shift 3
    local cmd="cd $REPO && bash $D/stage246/$* >> $D/adni/logs/$log 2>&1"
    until remote "runai training standard submit $name --project nglazman --image $IMAGE --run-as-user --large-shm \
        $EXCLUDE --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" > /dev/null 2>&1; do
        remote "runai training standard list --project nglazman 2>&1" | awk '{print $1}' | grep -qxF -- "$name" && break
        tries=$((tries + 1)); [ "$tries" -ge 72 ] && die "could not submit $name in 12 hours"
        say "could not submit $name (is runai logged in?); retrying in 10 minutes"; sleep 600
    done
    say "submitted $name"
    while true; do
        sleep 120
        if [ -z "$node" ]; then
            node=$(remote "runai training standard describe $name --project nglazman 2>&1" \
                | sed -n 's/.*Pod bound successfully to node \([^ ]*\).*/\1/p' | tail -n 1)
            [ -n "$node" ] && say "$name runs on $node"
            case "$node" in h1|h2|h3) die "$name was bound to $node, which the user excluded" ;; esac
        fi
        st=$(state_of "$log" "$word")
        case "$st" in done) say "$name DONE"; return ;; failed*) die "$name $st" ;; esac
        desc=$(remote "runai training standard describe $name --project nglazman 2>&1")
        phase=$(grep -m1 -E '^Phase:' <<< "$desc" | awk '{print $2}')
        [ "${phase,,}" = failed ] && die "$name: Run:ai says Failed"
        if [ -z "$phase" ] && grep -qi 'not found' <<< "$desc"; then
            gone=$((gone + 1)); [ "$gone" -ge 3 ] && die "$name: gone three polls in a row"
        else
            gone=0
        fi
    done
}


# 1. training ends (wait_s246.sh train reports each job done, failed or gone)
say "waiting for wait_s246.sh train (PID $WAITPID)"
while kill -0 "$WAITPID" 2> /dev/null; do sleep 300; done
tail -n 4 "$S/wait.log"
done_n=0
for s in 42 1 2; do remote "test -f $O/DONE_B_s$s" && done_n=$((done_n + 1)); done
say "$done_n of 3 B seeds done"

# 2. the early read's check
for f in job_compare246.sh job_s246_score.sh; do
    bash -n "$S/$f" || die "$f does not parse"
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage246/$f" && same "$S/$f" "$R/stage246/$f" || die "the copy of $f failed"
done
say "copied job_compare246.sh $(sha256sum $S/job_compare246.sh | cut -c1-12), job_s246_score.sh $(sha256sum $S/job_s246_score.sh | cut -c1-12)"
run_job burden-s246-compare stage246_compare.log compare job_compare246.sh
remote "grep -E '^s[0-9]+ |^EARLY READ' $A/logs/stage246_compare.log" | grep -vE "$IDS" | cut -c1-200
n=$(remote "grep -c -E '$IDS' $O/compare_early.json || true")
[ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$O/compare_early.json" "$S/compare_early.json" && say "copied compare_early.json"

# 3. the final scoring
[ "$done_n" -ge 2 ] || die "$done_n B seeds done: gate T fails; not scoring"
run_job burden-s246-score-final stage246_score_final.log scoring job_s246_score.sh
mkdir -p "$S/logs"
for f in score.json finals.txt rules.txt rules.json logs/score.log logs/rules.log; do
    n=$(remote "test -f $O/$f && { grep -c -E '$IDS' $O/$f || true; } || echo missing")
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$O/$f" "$S/$f" && say "copied $f";
    else say "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$S/score.json" ]; then
    PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" "$S/score246.py" rules "$S/score.json" \
        --gates "$P/gates.json" --counts "$P/bank_counts.json" --finals "$S/finals.txt" --summary "$S/rules_pc.txt" > /dev/null
    if cmp -s "$S/rules.txt" "$S/rules_pc.txt"; then say "the PC reads the same rules (rules.txt)";
    else say "the PC's rules_pc.txt differs from the cluster's rules.txt"; fi
fi
say "FINAL DONE"
