#!/bin/bash
# Stage 246's preprocessing on the cluster (rules in causal/stage246/NOTES.md). The user allowed this stage's CPU
# preprocessing jobs without asking each time (17 Dec, "Yes, preprocessing only") and said not to run on the h nodes
# ("dont run it on the h nodes", 17 Dec): every job is submitted with --exclude-node h1, h2 and h3, and the driver reads
# the node each job was bound to and stops if it is one of them. Training and scoring jobs are not submitted here.
# A chain shard ends FAILED when its self-test on the template fails or too many of its scans fail (extra246.chain).
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage246/pre246.sh            # checks only, prints the submits
#   setsid nohup bash .../stage246/pre246.sh > .../stage246/pre/run.log 2>&1 &      # PID in pre/run.pid
# Steps, each skipped when its log on the cluster already ends DONE (so a rerun resumes):
#   1. select (burden-s246-select, preproc246 image): the people and files, counts back (selection_counts.json);
#   2. chain (burden-s246-chain0..5, preproc246 image, 16 workers each): the bank's chain for every person;
#   3. bank (burden-s246-bank, multiview-crl image): QC, the bank's steps, the frozen residual, gates P and E.
# Only counts and gate summaries come back, each checked for an ID before it is kept. No ADNI data moves to the PC.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage246
P=$(pwd)/$S/pre
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
O=$A/stage246
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
TEMPLATE=/home/ng24/projects/mri_preproc/mni/icbm_avg_152_t1_tal_lin.nii
VISIT1=/data/natalia/longitudinal/visit1_image_ids.csv
PRE_IMAGE=aicregistry:5000/nglazman:preproc246
BANK_IMAGE=aicregistry:5000/nglazman:multiview-crl
SHARDS=6
WORKERS=16
EXCLUDE="--exclude-node h1 --exclude-node h2 --exclude-node h3"
mkdir -p "$P"
[ "${DRY:-0}" = 1 ] || echo $$ > "$P/run.pid"
say() { echo "$(date '+%F %H:%M') $*"; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
die() { say "STOPPED: $*"; exit 1; }
for n in h1 h2 h3; do grep -q -- "--exclude-node $n" <<< "$EXCLUDE" || die "the exclusions lack $n"; done

# Checks on the PC.
(cd "$S" && OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore "$PY" -m unittest -q test_extra246 > "$P/test.log" 2>&1) \
    || die "the tests fail (see $P/test.log)"
bash -n "$S/job_pre246.sh" || die "job_pre246.sh does not parse"
say "the tests pass on the PC; job_pre246.sh parses"
[ -s "$VISIT1" ] || die "missing $VISIT1"
# The modules the bank step imports on the cluster must be the PC's.
for f in "$D/adni_bank.py" "$D/residual.py" data/splits.py; do
    here=$(sha256sum "$f" | cut -c1-64)
    there=$(remote "sha256sum $REPO/$f 2> /dev/null" | cut -c1-64)
    [ "$here" = "$there" ] || die "$f differs on the cluster (or is missing)"
done
cmp -s "$S/residual_bank.py" "$D/residual_bank.py" || die "stage246/residual_bank.py is not the PC's residual_bank.py"
say "adni_bank.py, residual.py and data/splits.py are the PC's on the cluster; residual_bank.py goes as a stage copy"
missing=$(remote "for f in $A/bank_n4_96/manifest.csv $A/bank_n4_96/bank_meta.json $A/bank_n4_96/train_t1.npy \
    $A/bank_n4_96/train_flair.npy $A/bank_n4_96/basis_t1.npz $A/bank_n4_96/basis_flair.npz \
    $A/bank_n4_96.residual.log; do test -s \$f || echo \$f; done; \
    test -r /nfs/project/AMIGO/ADNI3/rawdata || echo AMIGO")
[ -z "$missing" ] || die "missing on the cluster: $missing"
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || die "runai cannot list jobs (log in on $HOST with runai login?)"
grep -qiE 'authentication failed|token has expired|runai login|unauthori' <<< "$jobs" && die "runai is not logged in"
say "inputs present on the cluster; Run:ai is logged in"

copy() {  # copy LOCAL REMOTE [code]: by checksum; a different file is refused, or for this stage's code moved aside
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "  $(basename "$2") already matches (${here:0:12})"; return; fi
    if [ -n "$there" ] && [ "${3:-}" = code ]; then
        run remote "mv $2 $2.${there:0:12}.old"
        echo "  $(basename "$2"): the cluster's copy (${there:0:12}) moved aside for ${here:0:12}"
    elif [ -n "$there" ]; then
        die "$2 exists and differs"
    fi
    run scp -q -o BatchMode=yes "$1" "$HOST:$2"
    [ "${DRY:-0}" = 1 ] || [ "$(remote "sha256sum $2" | cut -c1-64)" = "$here" ] || die "checksum differs for $2"
}
run remote "mkdir -p $R/stage246 $O/extra/logs $R/logs"
copy "$S/extra246.py" "$R/stage246/extra246.py" code
copy "$S/job_pre246.sh" "$R/stage246/job_pre246.sh" code
copy "$S/residual_bank.py" "$R/stage246/residual_bank.py" code
copy "$TEMPLATE" "$O/icbm_avg_152_t1_tal_lin.nii"
copy "$VISIT1" "$O/visit1_image_ids.csv"
say "copied (or already there): extra246.py, job_pre246.sh, residual_bank.py, the template, the visit-1 image IDs"

state_of() {  # state_of JOB LOG: done | failed: ... | running
    local tail
    tail=$(remote "grep -E '^[0-9-]+ [0-9:]+ stage 246 .*(DONE|FAILED)' $R/logs/$2 2> /dev/null | tail -1")
    case "$tail" in *FAILED*) echo "failed: ${tail#* stage 246 }" ;; *DONE*) echo done ;; *) echo running ;; esac
}
declare -A NAME  # step -> the Run:ai job name it was submitted under
submit() {  # submit JOB IMAGE CPU_REQ CPU_LIM MEM_REQ MEM_LIM LOG STEP...
    local job=$1 image=$2 creq=$3 clim=$4 mreq=$5 mlim=$6 log=$7 st name k=2
    shift 7
    st=$(state_of "$job" "$log")
    if [ "$st" = done ]; then say "$job: its log already says DONE; not submitted"; return; fi
    if [ "${st%%:*}" = failed ]; then  # an earlier attempt failed: its log is kept, renamed
        run remote "mv $R/logs/$log $R/logs/$log.$(date +%m%d_%H%M%S).failed"
        say "$job: the failed attempt's log moved aside"
    fi
    name=$job
    while grep -qw -- "$name" <<< "$jobs"; do name=$job-r$k; k=$((k + 1)); done  # never delete an old job
    NAME[$job]=$name
    local cmd="cd $REPO && bash $D/stage246/job_pre246.sh $* >> $D/logs/$log 2>&1"
    local line="runai training standard submit $name --project nglazman --image $image --run-as-user \
        --cpu-core-request $creq --cpu-core-limit $clim --cpu-memory-request $mreq --cpu-memory-limit $mlim \
        --host-path path=/nfs,mount=/nfs,readwrite $EXCLUDE --command -- bash -c \"$cmd\""
    if [ "${DRY:-0}" = 1 ]; then echo "+ remote $(xargs <<< "$line")"; return; fi
    remote "$line" > /dev/null || die "the submit of $name failed"
    say "submitted $name ($image, $creq-$clim CPUs, not on h1-h3)"
}
node_of() {  # node_of JOB: the node Run:ai bound the job's pod to (empty while unscheduled)
    remote "runai training standard describe $1 --project nglazman 2>&1" \
        | grep -oE 'Pod bound successfully to node [A-Za-z0-9-]+' | tail -1 | awk '{print $NF}'
}
wait_all() {  # wait_all "JOB:LOG ..."; returns when every job's log says DONE; stops on a failure
    [ "${DRY:-0}" = 1 ] && return
    local pending=$1 left job log st desc phase
    local -A gone=() node=()
    while [ -n "$pending" ]; do
        left=""
        for pair in $pending; do
            job=${pair%%:*}; log=${pair#*:}
            st=$(state_of "$job" "$log")
            if [ -z "${node[$job]:-}" ]; then
                node[$job]=$(node_of "${NAME[$job]:-$job}")
                if [ -n "${node[$job]}" ]; then
                    say "$job runs on ${node[$job]}"
                    case "${node[$job]}" in h1|h2|h3) die "$job was bound to ${node[$job]}, which the user excluded" ;; esac
                fi
            fi
            case "$st" in
            done) say "$job DONE${node[$job]:+ (on ${node[$job]})}" ;;
            failed*) die "$job $st" ;;
            *)
                desc=$(remote "runai training standard describe ${NAME[$job]:-$job} --project nglazman 2>&1")
                phase=$(grep -m1 -E '^Phase:' <<< "$desc" | awk '{print $2}')
                if [ "${phase,,}" = failed ]; then die "$job: Run:ai says Failed"; fi
                if [ -z "$phase" ] && grep -qi 'not found' <<< "$desc"; then
                    gone[$job]=$(( ${gone[$job]:-0} + 1 ))
                    [ "${gone[$job]}" -ge 3 ] && die "$job: gone three polls in a row"
                else
                    gone[$job]=0
                fi
                left="$left $pair" ;;
            esac
        done
        pending=$(xargs <<< "$left")
        [ -n "$pending" ] && sleep 180
    done
}
fetch() {  # fetch REMOTE LOCAL: kept only if it holds no ID
    [ "${DRY:-0}" = 1 ] && return
    scp -q -o BatchMode=yes "$HOST:$1" "$2.part" || die "the copy of $1 failed"
    if grep -aqE '[0-9]{3}_S_[0-9]{3,5}|sub-[A-Za-z0-9]|ses-[A-Za-z0-9]|I[0-9]{5,}' "$2.part"; then
        rm -f "$2.part"; die "$1 holds an ID; not kept"
    fi
    mv "$2.part" "$2"
}

submit burden-s246-select "$PRE_IMAGE" 4 8 16G 32G stage246_select.log select
wait_all "burden-s246-select:stage246_select.log"
fetch "$O/extra/selection_counts.json" "$P/selection_counts.json"
[ "${DRY:-0}" = 1 ] || { say "selection counts:"; cat "$P/selection_counts.json"; echo; }
pairs=""
for ((i = 0; i < SHARDS; i++)); do
    submit "burden-s246-chain$i" "$PRE_IMAGE" "$WORKERS" $((WORKERS + 8)) 72G 96G "stage246_chain$i.log" \
        chain "$i" "$SHARDS" "$WORKERS"
    pairs="$pairs burden-s246-chain$i:stage246_chain$i.log"
done
wait_all "$(xargs <<< "$pairs")"
for ((i = 0; i < SHARDS; i++)); do fetch "$R/logs/stage246_chain$i.log" "$P/chain$i.log"; done
[ "${DRY:-0}" = 1 ] || { say "chain counts:"; grep -h '^shard [0-9]*: {' "$P"/chain*.log; }
submit burden-s246-bank "$BANK_IMAGE" "$WORKERS" $((WORKERS + 8)) 64G 96G stage246_bank.log bank "$WORKERS"
wait_all "burden-s246-bank:stage246_bank.log"
fetch "$O/extra/bank_counts.json" "$P/bank_counts.json"
fetch "$O/extra/gates.json" "$P/gates.json"
fetch "$R/logs/stage246_bank.log" "$P/bank.log"
[ "${DRY:-0}" = 1 ] && { say "dry run: nothing copied or submitted"; exit 0; }
say "gates:"; cat "$P/gates.json"; echo
say "stage 246 preprocessing DONE"
