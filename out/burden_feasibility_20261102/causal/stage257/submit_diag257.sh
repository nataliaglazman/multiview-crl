#!/bin/bash
# Submits stage 257's diagnostic of gate G2 on V6's box 214 (burden-s257-diag, CPU; the user, 18 Dec: "Run the
# diagnostic"). Read-only checks first, every problem listed before it stops:
#   here     test_diag257.py passed on this diag257.py; all five parts of test_score257.py passed on the amended code;
#   cluster  stage257/a4/'s code, the published reports, the box map, the saved components' summary and every module the
#            job imports are the PC's (region_adni.py: the cluster's recorded copy); no job, log or diagnostic exists.
# Then it copies diag257.py and job_diag257.sh into stage257/diag/ (checksums checked), submits and starts
# wait_diag257.sh. No ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage257
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s257-diag
LOG=stage257-diag.log
problems=0
bad() { echo "NOT READY: $1"; problems=$((problems + 1)); }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
sha() { sha256sum "$1" 2> /dev/null | cut -c1-64; }

# here
grep -q "TESTDIAG257 PASSES with diag257.py $(sha "$S/diag257.py" | cut -c1-12)" "$S/test_diag.log" 2> /dev/null \
    || bad "test_diag257.py has not passed on this diag257.py"
code=$(for f in core257.py score257.py nets257.py; do printf "%s %s, " "$f" "$(sha "$S/$f" | cut -c1-12)"; done)
for part in basics worlds codes fine nets; do
    grep -q "TEST257 $part PASSES with ${code%, }" "$S/test_$part.log" 2> /dev/null \
        || bad "test_score257.py's $part part has not passed on this code (${code%, })"
done
echo "checks here done"

# the cluster
there=$(remote "cd $R && sha256sum stage257/a4/core257.py stage257/a4/score257.py adni/stage252/score.json \
    adni/stage212/parcels212.npz adni/stage257/components/components257.json adni_bank.py \
    stage156/{region_adni,crop_gate,read_map,adni_anchors,adni_audit,shared_measures,name_content,code_to_code}.py \
    stage179/score179.py stage190/score190.py stage212/score212.py stage213/score213.py stage218/score218.py \
    stage223/score223.py stage234/score234.py stage235/{core235,score235}.py stage241/{score241,noise241}.py \
    stage243/score243.py stage245/score245.py stage247/score247.py stage252/score252.py stage254/core254.py 2>&1 || true")
while read -r file here; do
    got=$(awk -v f="$file" '$2 == f {print $1}' <<< "$there")
    [ "$file" = stage156/region_adni.py ] && [ "$got" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ -n "$got" ] && [ "$got" = "$(sha "$here")" ] || bad "the cluster's $file is not the PC's"
done <<LIST
stage257/a4/core257.py $S/core257.py
stage257/a4/score257.py $S/score257.py
adni/stage252/score.json $D/causal/stage252/run/score.json
adni/stage212/parcels212.npz $D/causal/stage212/run/parcels212.npz
adni/stage257/components/components257.json $S/run/components257.json
adni_bank.py $D/adni_bank.py
$(for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    echo "stage156/$m.py $D/causal/stage156/$m.py"; done)
$(for m in stage179/score179 stage190/score190 stage212/score212 stage213/score213 stage218/score218 stage223/score223 \
           stage234/score234 stage235/core235 stage235/score235 stage241/score241 stage241/noise241 stage243/score243 \
           stage245/score245 stage247/score247 stage252/score252 stage254/core254; do echo "$m.py $D/causal/$m.py"; done)
LIST
if jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1"); then
    ! grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" || bad "a $JOB job already exists"
else
    bad "runai cannot list jobs (log in on $HOST with runai login?): $(tail -1 <<< "$jobs")"
fi
taken=$(remote "cd $R && ls -d logs/$LOG adni/stage257/diag/diag.json 2> /dev/null || true")
[ -z "$taken" ] || bad "already on the cluster: $(echo $taken)"
[ "$problems" = 0 ] || { echo "$problems problem(s): nothing copied or submitted"; exit 1; }
echo "checks passed"

copy() {
    local here there
    here=$(sha "$1")
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs"; exit 1; }
    run scp -q -o BatchMode=yes "$1" "$HOST:$R/$2"
    [ "${DRY:-0}" = 1 ] && return
    [ "$(remote "sha256sum $R/$2" | cut -c1-64)" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
    echo "copied $2 (${here:0:12})"
}
run remote "mkdir -p $R/stage257/diag"
for f in diag257.py job_diag257.sh; do copy "$S/$f" "stage257/diag/$f"; done
cmd="cd $REPO && bash $D/stage257/diag/job_diag257.sh >> $D/logs/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 20 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "submitted $JOB (log $D/logs/$LOG)"
mkdir -p "$S/run/diag"; setsid nohup bash "$S/wait_diag257.sh" >> "$S/run/diag/wait.log" 2>&1 < /dev/null &
echo "wait_diag257.sh started (PID in $S/run/diag/wait.pid)"
