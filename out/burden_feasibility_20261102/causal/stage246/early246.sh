#!/bin/bash
# Stage 246, early read at step 20,000 (NOTES.md, 17 Dec about 16:35; the user: "Read step 20k early"). On the PC:
#   1. waits until all three B logs pass step 20,500 with model_20000.pt kept (stops if a training job fails);
#   2. copies job_early246.sh and job_s246_score.sh (its early mode) to the cluster, checksums checked, and runs the CPU
#      export job burden-s246-early (not on h1-h3);
#   3. only if pre/early_score_ok exists (the user's OK to score, quoted in it): runs burden-s246-score-early
#      (job_s246_score.sh early), copies back adni/stage246/early's aggregates (each checked for anything shaped like a
#      subject ID) to causal/stage246/early/, and reads the rules again on the PC. Without the file it stops after 2.
#   setsid nohup bash out/burden_feasibility_20261102/causal/stage246/early246.sh > .../stage246/pre/early.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage246
P=$(pwd)/$S/pre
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
echo $$ > "$P/early.pid"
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
        remote "runai training standard list --project nglazman 2>&1" | grep -qw -- "$name" && break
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

# 1. step 20,500 in all three B logs, model_20000.pt kept
say "waiting for the three B runs to pass step 20,500"
while true; do
    ready=0 report=""
    for s in 42 1 2; do
        line=$(remote "grep -E '^step +[0-9]+ ' $A/logs/$RUN$s.log | tail -n 1 | awk '{print \$2}'; \
            test -f $A/runs/$RUN$s/model_20000.pt && echo kept; \
            { grep -c 'stage 246 train s$s FAILED' $A/logs/stage246_B_s$s.log || true; }" 2> /dev/null) || { report=unreachable; break; }
        step=$(sed -n 1p <<< "$line"); kept=$(grep -c '^kept$' <<< "$line"); failed=$(tail -n 1 <<< "$line")
        [ "${failed:-0}" -gt 0 ] && die "B seed $s's training job FAILED (adni/logs/stage246_B_s$s.log)"
        report="$report s$s ${step:-?}"
        [ "${step:-0}" -ge 20500 ] && [ "$kept" = 1 ] && ready=$((ready + 1))
    done
    say "steps:$report"
    [ "$ready" = 3 ] && break
    sleep 600
done

# 2. the export job
for f in job_early246.sh job_s246_score.sh; do
    bash -n "$S/$f" || die "$f does not parse"
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage246/$f" && same "$S/$f" "$R/stage246/$f" || die "the copy of $f failed"
done
say "copied job_early246.sh $(sha256sum $S/job_early246.sh | cut -c1-12), job_s246_score.sh $(sha256sum $S/job_s246_score.sh | cut -c1-12)"
run_job burden-s246-early stage246_early.log early job_early246.sh
remote "grep -E '^[0-9a-f]{12} |exported at step' $A/logs/stage246_early.log" | grep -vE "$IDS"

# 3. scoring, only on the user's OK
if [ ! -f "$P/early_score_ok" ]; then
    say "the step-20,000 exports are made; scoring waits for the user's OK (pre/early_score_ok)"
    say "EARLY EXPORT DONE"
    exit 0
fi
say "the user's OK to score: $(head -c 300 "$P/early_score_ok")"
run_job burden-s246-score-early stage246_score_early.log "scoring early" job_s246_score.sh early
mkdir -p "$S/early/logs"
for f in score.json finals.txt rules.txt rules.json logs/score.log logs/rules.log; do
    n=$(remote "test -f $O/early/$f && { grep -c -E '$IDS' $O/early/$f || true; } || echo missing")
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$O/early/$f" "$S/early/$f" && say "copied early/$f";
    else say "not copied ($n lines shaped like a subject ID, or missing): early/$f"; fi
done
cp "$P/gates.json" "$S/early/gates.json" 2> /dev/null
n=$(remote "grep -c -E '$IDS' $O/extra/bank_counts.json || true")
[ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$O/extra/bank_counts.json" "$S/early/bank_counts.json"
if [ -f "$S/early/score.json" ]; then
    PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" "$S/score246.py" rules \
        "$S/early/score.json" --gates "$S/early/gates.json" --counts "$S/early/bank_counts.json" --finals "$S/early/finals.txt" \
        --summary "$S/early/rules_pc.txt" > /dev/null
    if cmp -s "$S/early/rules.txt" "$S/early/rules_pc.txt"; then say "the PC reads the same rules (early/rules.txt)";
    else say "the PC's early/rules_pc.txt differs from the cluster's early/rules.txt"; fi
fi
say "EARLY DONE"
