#!/bin/bash
# Stage 246, gate P on the PC's stored visit-1 scans (correction 3; the user's OK, 17 Dec about 11:55, to copy 20 drawn
# bank training people's raw visit-1 T1 and FLAIR from the PC to the cluster for this check only). CPU preprocessing
# jobs (allowed without asking), not on h1-h3. It waits for pre246.sh (the extra bank built, its log DONE), then:
#   1. copies extra246.py (with gate_p_draw) and job_gatep246.sh to the cluster (checksums checked; the cluster's older
#      extra246.py moved aside);
#   2. draw (burden-s246-gatep-draw, preproc246 image): the 20 people;
#   3. copies each drawn person's stored visit-1 T1 and FLAIR (.nii only, no sidecars) from the PC's
#      /data/natalia/longitudinal/visit1/nifti to adni/stage246/gate_p_raw/<subject>/{t1,flair}.nii. The 20 names are
#      read over ssh into memory only: never written on the PC, never printed. Each file's sidecar must name its kind
#      (MPRAGE, SPGR or T1; FLAIR) and its checksum must be equal on both sides;
#   4. chain (burden-s246-gatep-chain, preproc246 image, 16 workers);
#   5. bank (burden-s246-gatep-bank, multiview-crl image): the gate-P bank, then gates P and E again;
#   6. fetches gates.json (aggregates; refused if it holds an ID) to pre/gates.json and prints gate P.
#   setsid nohup bash out/burden_feasibility_20261102/causal/stage246/gatep246.sh > .../stage246/pre/gatep.log 2>&1 &
# pre246.sh's functions, adapted.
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
STORE=/data/natalia/longitudinal/visit1/nifti
PRE_IMAGE=aicregistry:5000/nglazman:preproc246
BANK_IMAGE=aicregistry:5000/nglazman:multiview-crl
EXCLUDE="--exclude-node h1 --exclude-node h2 --exclude-node h3"
JOB=job_gatep246.sh
echo $$ > "$P/gatep.pid"
say() { echo "$(date '+%F %H:%M') $*"; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
die() { say "STOPPED: $*"; exit 1; }
for n in h1 h2 h3; do grep -q -- "--exclude-node $n" <<< "$EXCLUDE" || die "the exclusions lack $n"; done
state_of() {  # state_of LOG: done | failed: ... | running
    local tail
    tail=$(remote "grep -E '^[0-9-]+ [0-9:]+ stage 246 .*(DONE|FAILED)' $R/logs/$1 2> /dev/null | tail -1")
    case "$tail" in *FAILED*) echo "failed: ${tail#* stage 246 }" ;; *DONE*) echo done ;; *) echo running ;; esac
}
same() {  # same LOCAL REMOTE
    [ "$(sha256sum "$1" | cut -c1-64)" = "$(remote "sha256sum $2 2> /dev/null" | cut -c1-64)" ]
}

# 0. pre246.sh first: the extra bank built and its gates read
pid=$(cat "$P/run.pid" 2> /dev/null)
if [ -n "$pid" ]; then
    while kill -0 "$pid" 2> /dev/null; do sleep 300; done
fi
[ "$(state_of stage246_bank.log)" = done ] || die "pre246.sh's bank step is not DONE (see pre/run.log)"
remote "test -f $O/extra/gates.json" || die "no gates.json from the bank step"
say "pre246.sh finished: the extra bank is built"

# 1. the code
here=$(sha256sum "$S/extra246.py" | cut -c1-12)
there=$(remote "sha256sum $R/stage246/extra246.py" | cut -c1-12)
if [ "$here" != "$there" ]; then
    remote "mv $R/stage246/extra246.py $R/stage246/extra246.py.$there.old" || die "cannot move the cluster's extra246.py"
    scp -q -o BatchMode=yes "$S/extra246.py" "$HOST:$R/stage246/extra246.py" || die "the copy of extra246.py failed"
    say "extra246.py: the cluster's copy ($there) moved aside for $here"
fi
scp -q -o BatchMode=yes "$S/$JOB" "$HOST:$R/stage246/$JOB" || die "the copy of $JOB failed"
same "$S/extra246.py" "$R/stage246/extra246.py" && same "$S/$JOB" "$R/stage246/$JOB" || die "the cluster's copies differ"
say "copied: extra246.py $here, $JOB $(sha256sum "$S/$JOB" | cut -c1-12)"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || die "runai cannot list jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && die "runai is not logged in"

declare -A NAME
submit() {  # submit JOB IMAGE CPU_REQ CPU_LIM MEM_REQ MEM_LIM LOG STEP...
    local job=$1 image=$2 creq=$3 clim=$4 mreq=$5 mlim=$6 log=$7 st name k=2
    shift 7
    st=$(state_of "$log")
    if [ "$st" = done ]; then say "$job: its log already says DONE; not submitted"; NAME[$job]=$job; return; fi
    if [ "${st%%:*}" = failed ]; then
        remote "mv $R/logs/$log $R/logs/$log.$(date +%m%d_%H%M%S).failed"
        say "$job: the failed attempt's log moved aside"
    fi
    name=$job
    while grep -qw -- "$name" <<< "$jobs"; do name=$job-r$k; k=$((k + 1)); done  # never delete an old job
    NAME[$job]=$name
    local cmd="cd $REPO && bash $D/stage246/$JOB $* >> $D/logs/$log 2>&1"
    remote "runai training standard submit $name --project nglazman --image $image --run-as-user \
        --cpu-core-request $creq --cpu-core-limit $clim --cpu-memory-request $mreq --cpu-memory-limit $mlim \
        --host-path path=/nfs,mount=/nfs,readwrite $EXCLUDE --command -- bash -c \"$cmd\"" > /dev/null \
        || die "the submit of $name failed"
    jobs="$jobs $name"
    say "submitted $name ($image, $creq-$clim CPUs, not on h1-h3)"
}
node_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1" \
        | grep -oE 'Pod bound successfully to node [A-Za-z0-9-]+' | tail -1 | awk '{print $NF}'
}
wait_one() {  # wait_one JOB LOG: returns when the log says DONE; stops on a failure
    local job=$1 log=$2 st desc phase node="" gone=0
    while true; do
        st=$(state_of "$log")
        if [ -z "$node" ]; then
            node=$(node_of "${NAME[$job]}")
            if [ -n "$node" ]; then
                say "$job runs on $node"
                case "$node" in h1|h2|h3) die "$job was bound to $node, which the user excluded" ;; esac
            fi
        fi
        case "$st" in
        done) say "$job DONE"; return ;;
        failed*) die "$job $st" ;;
        esac
        desc=$(remote "runai training standard describe ${NAME[$job]} --project nglazman 2>&1")
        phase=$(grep -m1 -E '^Phase:' <<< "$desc" | awk '{print $2}')
        [ "${phase,,}" = failed ] && die "$job: Run:ai says Failed"
        if [ -z "$phase" ] && grep -qi 'not found' <<< "$desc"; then
            gone=$((gone + 1)); [ "$gone" -ge 3 ] && die "$job: gone three polls in a row"
        else
            gone=0
        fi
        sleep 120
    done
}

# 2. the draw
submit burden-s246-gatep-draw "$PRE_IMAGE" 2 4 8G 16G stage246_gatep_draw.log draw
wait_one burden-s246-gatep-draw stage246_gatep_draw.log

# 3. the 20 people's stored visit-1 scans to the cluster (names in memory only; nothing per person printed)
mapfile -t subs < <(remote "tail -n +2 $O/extra/selection_gate_p.csv | tr -d '\r' | cut -d, -f3")
[ "${#subs[@]}" = 20 ] || die "the draw lists ${#subs[@]} people, not 20"
copied=0 refused=0
for sub in "${subs[@]}"; do
    for pair in t1:t1 flair:t2; do
        view=${pair%%:*} folder=${pair#*:}
        mapfile -t hits < <(find "$STORE/$sub/$folder/stored" -maxdepth 1 -name '*.nii' 2> /dev/null)
        if [ "${#hits[@]}" != 1 ]; then refused=$((refused + 1)); continue; fi
        desc=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('SeriesDescription', ''))" \
            "${hits[0]%.nii}.json" 2> /dev/null)
        case "$view:${desc^^}" in t1:*MPRAGE*|t1:*SPGR*|t1:*T1*|flair:*FLAIR*) ;; *) refused=$((refused + 1)); continue ;; esac
        if remote "test -s $O/gate_p_raw/$sub/$view.nii" && same "${hits[0]}" "$O/gate_p_raw/$sub/$view.nii"; then
            copied=$((copied + 1)); continue  # a rerun: already there
        fi
        remote "mkdir -p $O/gate_p_raw/$sub" && scp -q -o BatchMode=yes "${hits[0]}" "$HOST:$O/gate_p_raw/$sub/$view.nii" \
            && same "${hits[0]}" "$O/gate_p_raw/$sub/$view.nii" && copied=$((copied + 1)) || refused=$((refused + 1))
    done
done
unset subs hits sub desc
[ "$copied" = 40 ] && [ "$refused" = 0 ] || die "gate P's copy: $copied of 40 files copied and checked, $refused refused"
say "gate P's copy: 40 files (20 people's stored visit-1 T1 and FLAIR) on the cluster, checksums equal on both sides"

# 4. the chain; 5. the bank and the gates
submit burden-s246-gatep-chain "$PRE_IMAGE" 16 24 48G 64G stage246_gatep_chain.log chain 16
wait_one burden-s246-gatep-chain stage246_gatep_chain.log
submit burden-s246-gatep-bank "$BANK_IMAGE" 8 16 32G 64G stage246_gatep_bank.log bank 8
wait_one burden-s246-gatep-bank stage246_gatep_bank.log

# 6. gates.json back (aggregates only)
scp -q -o BatchMode=yes "$HOST:$O/extra/gates.json" "$P/gates.json.part" || die "the copy of gates.json failed"
if grep -aqE '[0-9]{3}_S_[0-9]{3,5}|sub-[A-Za-z0-9]|ses-[A-Za-z0-9]|I[0-9]{5,}' "$P/gates.json.part"; then
    rm -f "$P/gates.json.part"; die "gates.json holds an ID; not kept"
fi
mv "$P/gates.json.part" "$P/gates.json"
python3 -c "
import json
g = json.load(open('$P/gates.json'))
p, e = g['P'], g['E']
print('gate P', 'PASSES' if p.get('pass') else 'FAILS', json.dumps({k: p[k] for k in p if k != 'note'}))
print('gate E', 'passes' if e.get('pass') else 'FAILS', 'rows', e['rows'], 'sha256', e['sha256'][:12])"
say "GATE P DONE"
