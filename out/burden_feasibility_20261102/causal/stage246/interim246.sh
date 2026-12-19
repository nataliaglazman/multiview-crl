#!/bin/bash
# Stage 246, interim read at step 40,000 (NOTES.md, 18 Dec 17:05; the user: "Yes, step 40k"). Described only. On the PC:
#   1. checks that all three B runs keep model_40000.pt;
#   2. copies job_interim246.sh to the cluster (checksum checked) and runs the CPU job burden-s246-interim40k
#      (not on h1-h3): the step-40,000 exports, then score246.py with them in the step-50,000 slot;
#   3. copies back adni/stage246/interim40k's aggregates (each checked for anything shaped like a subject ID) to
#      causal/stage246/interim40k/, reads the rules again on the PC, checks gate I (the step-20,000 lines equal
#      early/rules.txt's) and writes summary.txt (step 40,000 named as such, beside step 20,000 and CV).
#   setsid nohup bash out/burden_feasibility_20261102/causal/stage246/interim246.sh > .../stage246/pre/interim.log 2>&1 &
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
NAME=burden-s246-interim40k
echo $$ > "$P/interim.pid"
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
    local name=$1 log=$2 word=$3 tries=0 node="" gone=0 st phase desc jobs
    shift 3
    local cmd="cd $REPO && bash $D/stage246/$* >> $D/adni/logs/$log 2>&1"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") || die "cannot list Run:ai jobs"
    awk '{print $1}' <<< "$jobs" | grep -qxF -- "$name" && die "$name already exists on Run:ai"
    until remote "runai training standard submit $name --project nglazman --image $IMAGE --run-as-user --large-shm \
        $EXCLUDE --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\"" > /dev/null 2>&1; do
        jobs=$(remote "runai training standard list --project nglazman 2>&1")
        awk '{print $1}' <<< "$jobs" | grep -qxF -- "$name" && break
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

# 1. model_40000.pt kept in all three B runs
for s in 42 1 2; do
    remote "test -f $A/runs/$RUN$s/model_40000.pt" || die "B seed $s has no model_40000.pt"
done
say "model_40000.pt kept in all three B runs"

# 2. the job
bash -n "$S/job_interim246.sh" || die "job_interim246.sh does not parse"
for f in score246.py export246.py warm.py core246.py core240.py batches.py extra246.py; do
    same "$S/$f" "$R/stage246/$f" && say "$f: the PC's copy equals the cluster's" || say "$f: the PC's copy differs from the cluster's (the job uses the cluster's)"
done
scp -q -o BatchMode=yes "$S/job_interim246.sh" "$HOST:$R/stage246/job_interim246.sh" \
    && same "$S/job_interim246.sh" "$R/stage246/job_interim246.sh" || die "the copy of job_interim246.sh failed"
say "copied job_interim246.sh $(sha256sum $S/job_interim246.sh | cut -c1-12)"
run_job $NAME stage246_interim40k.log interim40k job_interim246.sh
remote "grep -E '^[0-9a-f]{12} |exported at step|frozen early|links:|nothing missing' $A/logs/stage246_interim40k.log" | grep -vE "$IDS"

# 3. the aggregates, the PC's re-read, gate I and the summary
W=$S/interim40k
mkdir -p "$W/logs"
for f in score.json finals.txt rules.txt rules.json logs/score.log logs/rules.log; do
    n=$(remote "test -f $O/interim40k/$f && { grep -c -E '$IDS' $O/interim40k/$f || true; } || echo missing")
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$O/interim40k/$f" "$W/$f" && say "copied interim40k/$f";
    else say "not copied ($n lines shaped like a subject ID, or missing): interim40k/$f"; fi
done
[ -f "$W/score.json" ] && [ -f "$W/rules.txt" ] || die "no score.json or rules.txt came back"
PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" "$S/score246.py" rules \
    "$W/score.json" --gates "$S/early/gates.json" --counts "$S/early/bank_counts.json" --finals "$W/finals.txt" \
    --summary "$W/rules_pc.txt" > /dev/null || say "the PC's re-read failed"
if cmp -s "$W/rules.txt" "$W/rules_pc.txt"; then say "the PC reads the same rules (interim40k/rules.txt)";
else say "the PC's interim40k/rules_pc.txt differs from the cluster's interim40k/rules.txt"; fi
"$PY" "$S/interim_summary246.py" "$S/early/rules.txt" "$W/rules.txt" "$W/score.json" "$W/summary.txt"
st=$?
[ -f "$W/summary.txt" ] || die "interim_summary246.py wrote no summary.txt (status $st)"
cat "$W/summary.txt"
[ "$st" = 2 ] && say "GATE I FAILS: nothing of the interim read is quoted"
[ "$st" = 0 ] || [ "$st" = 2 ] || die "interim_summary246.py exited with status $st"
say "INTERIM DONE"
