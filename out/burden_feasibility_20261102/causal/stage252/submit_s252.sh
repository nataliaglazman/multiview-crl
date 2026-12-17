#!/bin/bash
# Stage 252's job (rules in causal/stage252/NOTES.md): one Run:ai GPU job, burden-s252, submitted only with the user's OK.
# Read-only checks first, every problem listed before it stops:
#   here     the stand-in tests passed on this very code; the margin check is finished and gave score252.py's margin; the five exported
#            networks are the ones test_score252.py's `networks` check passed on (parity file and weights by sha256);
#   cluster  stage 235's score.json, stage 212's boxes and every module the job imports are the PC's (region_adni.py: the
#            cluster's recorded copy, as for stages 190, 235 and 243); every input exists; no burden-s252 job, result,
#            log or code folder yet.
# Then it copies the code and the networks into stage252/ (checksums checked), submits, and starts wait_s252.sh. No ADNI
# data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage252
NETS=/data/natalia/dino/stage252_networks
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
CODE="score252.py nets252.py anatomix_network.py ANATOMIX_LICENSE job_s252.sh"
problems=0
bad() { echo "NOT READY: $1"; problems=$((problems + 1)); }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
sha() { sha256sum "$1" 2> /dev/null | cut -c1-64; }

# here
code="score252.py $(sha "$S/score252.py" | cut -c1-12), nets252.py $(sha "$S/nets252.py" | cut -c1-12)"
for part in basics plain planted; do
    grep -q "TEST252 $part PASSES with $code" "$S/test_$part.log" 2> /dev/null \
        || bad "test_score252.py's $part part has not passed on this code ($code)"
done
python3 - "$S" 2> /dev/null <<'PY' || bad "the margin check is missing, unfinished or gives another margin than score252.py's"
import json, re, sys
s = json.load(open(f"{sys.argv[1]}/noise252.json"))["summary"]
margin = float(re.search(r"MARGIN, READ_TOL, VENT_RAW = ([\d.]+),", open(f"{sys.argv[1]}/score252.py").read()).group(1))
sys.exit(not (s["runs"] >= 100 and abs(s["margin"] - margin) < 1e-9))
PY
weights=$(python3 - "$NETS" 2> /dev/null <<'PY' || true
import hashlib, json, sys
p = json.load(open(f"{sys.argv[1]}/parity252.json"))["networks"]
print(" ".join(n for n, x in p.items() if hashlib.sha256(open(f"{sys.argv[1]}/{n}.pt", "rb").read()).hexdigest() == x["sha256"]))
PY
)
[ "$(wc -w <<< "$weights")" = 5 ] || bad "the five exported networks are not all in $NETS with their parity file's checksums"
[ -s "$NETS/parity252.json" ] && grep -q "TEST252 networks PASSES with $code on parity252.json $(sha "$NETS/parity252.json" \
    | cut -c1-12)" "$S/test_networks.log" 2> /dev/null || bad "test_score252.py's networks part has not passed on them"
echo "checks here done"

# the cluster
there=$(remote "cd $R && sha256sum adni/stage235/score.json adni/stage212/parcels212.npz adni_bank.py \
    stage156/{region_adni,crop_gate,read_map,adni_anchors,adni_audit,shared_measures,name_content,code_to_code}.py \
    stage179/score179.py stage190/score190.py stage212/score212.py stage213/score213.py stage223/score223.py \
    stage235/{core235,score235}.py 2>&1 || true")
while read -r file here; do
    got=$(awk -v f="$file" '$2 == f {print $1}' <<< "$there")
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd), as for stages 190, 223, 227, 235 and 243
    [ "$file" = stage156/region_adni.py ] && [ "$got" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ -n "$got" ] && [ "$got" = "$(sha "$here")" ] || bad "the cluster's $file is not the PC's"
done <<LIST
adni/stage235/score.json $D/causal/stage235/run/score.json
adni/stage212/parcels212.npz $D/causal/stage212/run/parcels212.npz
adni_bank.py $D/adni_bank.py
$(for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    echo "stage156/$m.py $D/causal/stage156/$m.py"; done)
$(for m in stage179/score179 stage190/score190 stage212/score212 stage213/score213 stage223/score223 stage235/core235 \
           stage235/score235; do echo "$m.py $D/causal/$m.py"; done)
LIST
need="bank_n4_96/manifest.csv bank_n4_96/bank_meta.json bank_n4_192/bank_meta.json stage156/work/inputs.npz"
need="$need stage105/anchors.csv stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for split in train val test; do
    for k in t1 flair ids; do need="$need bank_n4_96/${split}_$k.npy bank_n4_192/${split}_$k.npy"; done
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done; for d in stage156/floors stage150; do test -d \$d || echo \$d; done")
[ -z "$missing" ] || bad "missing on the cluster: $missing"
if jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1"); then
    ! grep -qw "burden-s252" <<< "$jobs" || bad "a burden-s252 job already exists"
else
    bad "runai cannot list jobs (log in on $HOST with runai login?): $(tail -1 <<< "$jobs")"
fi
taken=$(remote "ls -d $A/stage252 $R/logs/stage252.log $R/stage252 2> /dev/null || true")
[ -z "$taken" ] || bad "already on the cluster: $taken"
[ "$problems" = 0 ] || { echo "$problems problem(s): nothing copied or submitted"; exit 1; }
echo "checks passed"

copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$R/$2"
    [ "${DRY:-0}" = 1 ] && return
    [ "$(remote "sha256sum $R/$2" | cut -c1-64)" = "$(sha "$1")" ] || { echo "checksum differs for $2"; exit 1; }
    echo "copied $2 ($(sha "$1" | cut -c1-12))"
}
run remote "mkdir -p $R/stage252/networks"
for f in $CODE; do copy "$S/$f" "stage252/$f"; done
for n in $weights; do copy "$NETS/$n.pt" "stage252/networks/$n.pt"; done
copy "$NETS/parity252.json" stage252/networks/parity252.json
cmd="cd $REPO && bash $D/stage252/job_s252.sh >> $D/logs/stage252.log 2>&1"
run remote "runai training standard submit burden-s252 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "submitted burden-s252 (log $D/logs/stage252.log)"
mkdir -p "$S/run"; setsid nohup bash "$S/wait_s252.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
echo "wait_s252.sh started (PID in $S/run/wait.pid)"
