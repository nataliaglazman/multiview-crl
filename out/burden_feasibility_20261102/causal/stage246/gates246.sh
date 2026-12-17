#!/bin/bash
# Stage 246, correction 4 (17 Dec about 15:30; the user: "Correct and submit"): gates P and E read again on the cluster
# from the same gate-P bank by the corrected gate_p (nothing redrawn, nothing reprocessed). A CPU job (allowed without
# asking), not on h1-h3. It:
#   1. copies extra246.py (corrected gate_p) and job_gatep246.sh (its gates step) to the cluster, checksums checked; the
#      cluster's older extra246.py is moved aside;
#   2. runs burden-s246-gatep-gates (multiview-crl image): the earlier gates.json kept as gates.json.before_correction4,
#      then extra246.py gates;
#   3. fetches gates.json (aggregates; refused if it holds an ID) to pre/gates.json, and checks that gate P passes, gate
#      E passes and E's pair is score246.GATE_E.
#   setsid nohup bash out/burden_feasibility_20261102/causal/stage246/gates246.sh > .../stage246/pre/gates.log 2>&1 &
# gatep246.sh's functions, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage246
P=$(pwd)/$S/pre
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
O=$R/adni/stage246
BANK_IMAGE=aicregistry:5000/nglazman:multiview-crl
EXCLUDE="--exclude-node h1 --exclude-node h2 --exclude-node h3"
JOB=job_gatep246.sh
LOG=stage246_gatep_gates.log
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
echo $$ > "$P/gates.pid"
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

# 0. the tests, with stage246/ first (the cluster's arrangement)
PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" -m unittest -q test_extra246 test_score246 \
    > /dev/null 2>&1 || die "the tests fail"
bash -n "$S/$JOB" || die "$JOB does not parse"
[ "$(state_of $LOG)" = running ] || die "$LOG already says DONE or FAILED; move it aside first"
say "the tests pass on the PC; $JOB parses"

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

# 2. the job
name=burden-s246-gatep-gates k=2
while grep -qw -- "$name" <<< "$jobs"; do name=burden-s246-gatep-gates-r$k; k=$((k + 1)); done  # never delete a job
cmd="cd $REPO && bash $D/stage246/$JOB gates >> $D/logs/$LOG 2>&1"
remote "runai training standard submit $name --project nglazman --image $BANK_IMAGE --run-as-user \
    --cpu-core-request 2 --cpu-core-limit 4 --cpu-memory-request 16G --cpu-memory-limit 32G \
    --host-path path=/nfs,mount=/nfs,readwrite $EXCLUDE --command -- bash -c \"$cmd\"" > /dev/null \
    || die "the submit of $name failed"
say "submitted $name ($BANK_IMAGE, 2-4 CPUs, not on h1-h3)"
node="" gone=0
while true; do
    st=$(state_of $LOG)
    if [ -z "$node" ]; then
        node=$(remote "runai training standard describe $name --project nglazman 2>&1" \
            | grep -oE 'Pod bound successfully to node [A-Za-z0-9-]+' | tail -1 | awk '{print $NF}')
        if [ -n "$node" ]; then
            say "$name runs on $node"
            case "$node" in h1|h2|h3) die "$name was bound to $node, which the user excluded" ;; esac
        fi
    fi
    case "$st" in
    done) say "$name DONE"; break ;;
    failed*) die "$name $st" ;;
    esac
    desc=$(remote "runai training standard describe $name --project nglazman 2>&1")
    phase=$(grep -m1 -E '^Phase:' <<< "$desc" | awk '{print $2}')
    [ "${phase,,}" = failed ] && die "$name: Run:ai says Failed"
    if [ -z "$phase" ] && grep -qi 'not found' <<< "$desc"; then
        gone=$((gone + 1)); [ "$gone" -ge 3 ] && die "$name: gone three polls in a row"
    else
        gone=0
    fi
    sleep 60
done

# 3. gates.json back (aggregates only) and checked
scp -q -o BatchMode=yes "$HOST:$O/extra/gates.json" "$P/gates.json.part" || die "the copy of gates.json failed"
if grep -aqE '[0-9]{3}_S_[0-9]{3,5}|sub-[A-Za-z0-9]|ses-[A-Za-z0-9]|I[0-9]{5,}' "$P/gates.json.part"; then
    rm -f "$P/gates.json.part"; die "gates.json holds an ID; not kept"
fi
mv "$P/gates.json.part" "$P/gates.json"
PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" -c "
import json, score246
g = json.load(open('$P/gates.json'))
p, e = g['P'], g['E']
print('gate P', 'PASSES' if p.get('pass') else 'FAILS', json.dumps(p))
print('gate E', 'passes' if e.get('pass') else 'FAILS', 'rows', e['rows'], 'sha256', e['sha256'][:12])
assert p.get('pass') and e.get('pass'), 'a gate fails'
assert (e['rows'], e['sha256']) == (score246.GATE_E['rows'], score246.GATE_E['sha256']), 'E differs from GATE_E'" \
    || die "the gates do not pass as recorded"
say "GATES DONE"
