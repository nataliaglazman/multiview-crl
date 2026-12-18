#!/bin/bash
# Stage 256's re-read (fixed in causal/stage256/NOTES.md, 17 Dec 23:40): one Run:ai CPU job, burden-s256-w, submitted only
# with the user's OK. Read-only checks first, every problem listed before it stops:
#   here     the stand-in tests passed on this very code;
#   cluster  the first job's score.json is the PC's and its kept features and heads exist; stage 212's boxes, the first
#            job's code and every module the re-read imports are the PC's (region_adni.py: the cluster's recorded copy,
#            as for stages 190, 235, 243 and 252); stage 257's reader there is the PC's, so both stages read with one
#            reader; every input exists; no burden-s256-w job, re-read result, log or code yet.
# Then it copies the re-read's code into stage256/ (checksums checked), submits, and starts wait_s256w.sh. No ADNI data
# moves. DRY=1: checks only. CORES (default 16): the job's CPU cores and workers.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
C=$D/causal
S=$C/stage256
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s256-w
CORES=${CORES:-16}
NEW="reread256.py job_s256w.sh core257.py score257.py core254.py"  # the last three: stage 257's and 254's, unchanged
problems=0
bad() { echo "NOT READY: $1"; problems=$((problems + 1)); }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
sha() { sha256sum "$1" 2> /dev/null | cut -c1-64; }
src() { case "$1" in core257.py | score257.py) echo "$C/stage257/$1" ;; core254.py) echo "$C/stage254/$1" ;; *) echo "$S/$1" ;; esac; }

# here
code=""
for f in reread256.py score256.py heads256.py core257.py score257.py core254.py; do
    code="$code, $f $(sha "$(src "$f")" | cut -c1-12)"
done
code=${code#, }
for part in basics end; do
    grep -q "TEST256W $part PASSES with $code" "$S/test_w_$part.log" 2> /dev/null \
        || bad "test_reread256.py's $part part has not passed on this code ($code)"
done
echo "checks here done"

# the cluster
there=$(remote "cd $R && sha256sum adni/stage256/score.json adni/stage212/parcels212.npz adni_bank.py \
    stage256/{score256,heads256}.py stage257/{core257,score257}.py stage254/core254.py stage252/score252.py \
    stage156/{region_adni,crop_gate,read_map,adni_anchors,adni_audit,shared_measures,name_content,code_to_code}.py \
    stage179/score179.py stage190/score190.py stage212/score212.py stage218/score218.py \
    stage223/score223.py stage235/{core235,score235}.py 2>&1 || true")
while read -r file here; do
    got=$(awk -v f="$file" '$2 == f {print $1}' <<< "$there")
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd), as for stages 190, 223, 227, 235, 243 and 252
    [ "$file" = stage156/region_adni.py ] && [ "$got" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ -n "$got" ] && [ "$got" = "$(sha "$here")" ] || bad "the cluster's $file is not the PC's"
done <<LIST
adni/stage256/score.json $S/run/score.json
adni/stage212/parcels212.npz $C/stage212/run/parcels212.npz
adni_bank.py $D/adni_bank.py
stage256/score256.py $S/score256.py
stage256/heads256.py $S/heads256.py
stage257/core257.py $C/stage257/core257.py
stage257/score257.py $C/stage257/score257.py
stage254/core254.py $C/stage254/core254.py
$(for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    echo "stage156/$m.py $C/stage156/$m.py"; done)
$(for m in stage179/score179 stage190/score190 stage212/score212 stage218/score218 stage223/score223 \
           stage235/core235 stage235/score235 stage252/score252; do echo "$m.py $C/$m.py"; done)
LIST
need="bank_n4_96/manifest.csv bank_n4_96/bank_meta.json bank_n4_192/bank_meta.json stage156/work/inputs.npz"
need="$need stage105/anchors.csv stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
need="$need stage256/simclr_box_features.npz"
for split in train val test; do
    for k in t1 flair ids; do need="$need bank_n4_96/${split}_$k.npy bank_n4_192/${split}_$k.npy"; done
done
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz stage218/exports/s${s}_160k.npz"
    need="$need stage256/heads_s$s.pt"
done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done; for d in stage156/floors stage150; do test -d \$d || echo \$d; done")
[ -z "$missing" ] || bad "missing on the cluster: $missing"
if jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1"); then
    ! grep -qw -- "$JOB" <<< "$jobs" || bad "a $JOB job already exists"
else
    bad "runai cannot list jobs (log in on $HOST with runai login?): $(tail -1 <<< "$jobs")"
fi
taken=$(remote "ls -d $A/stage256/reread $R/logs/stage256_reread.log $(for f in $NEW; do printf '%s ' "$R/stage256/$f"; done) 2> /dev/null || true")
[ -z "$taken" ] || bad "already on the cluster: $taken"
[ "$problems" = 0 ] || { echo "$problems problem(s): nothing copied or submitted"; exit 1; }
echo "checks passed"

copy() {
    run scp -q -o BatchMode=yes "$1" "$HOST:$R/$2"
    [ "${DRY:-0}" = 1 ] && return
    [ "$(remote "sha256sum $R/$2" | cut -c1-64)" = "$(sha "$1")" ] || { echo "checksum differs for $2"; exit 1; }
    echo "copied $2 ($(sha "$1" | cut -c1-12))"
}
for f in $NEW; do copy "$(src "$f")" "stage256/$f"; done
cmd="cd $REPO && JOBS=$CORES bash $D/stage256/job_s256w.sh >> $D/logs/stage256_reread.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request $CORES --cpu-core-limit $CORES --cpu-memory-request 48G --cpu-memory-limit 96G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "submitted $JOB (log $D/logs/stage256_reread.log)"
mkdir -p "$S/run_w"; setsid nohup bash "$S/wait_s256w.sh" >> "$S/run_w/wait.log" 2>&1 < /dev/null &
echo "wait_s256w.sh started (PID in $S/run_w/wait.pid)"
