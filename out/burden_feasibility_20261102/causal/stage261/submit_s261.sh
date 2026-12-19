#!/bin/bash
# Submits stage 261's one Run:ai job (rules in causal/stage261/NOTES.md), only with the user's OK:
#   bash submit_s261.sh        burden-s261   CPU, 32 cores, no GPU
# Read-only checks first, every problem listed before it stops:
#   here     all four parts of test_score261.py passed on this very code; the full noise check's margins.json exists,
#            is the full plan and is the file amendment A1 rests on (873f90862f66), and NOTES.md records amendment A1;
#   cluster  every module the job imports is the PC's (region_adni.py: the cluster's recorded copy, as for stages 190
#            to 257); the three exports and the box map are the files stage 257 read (sha256); the bank's files exist;
#            no job, log or result of this stage.
# Then it copies the code and the margins into stage261/ (checksums checked), submits and starts wait_s261.sh. No ADNI
# data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage261
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s261
LOG=stage261.log
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
problems=0
bad() { echo "NOT READY: $1"; problems=$((problems + 1)); }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
sha() { sha256sum "$1" 2> /dev/null | cut -c1-64; }

# here
code=$(for f in core261.py score261.py noise261.py; do printf "%s %s, " "$f" "$(sha "$S/$f" | cut -c1-12)"; done)
for part in basics sanity noise standin; do
    grep -q "TEST261 $part PASSES with ${code%, }" "$S/test_$part.log" 2> /dev/null \
        || bad "test_score261.py's $part part has not passed on this code (${code%, })"
done
M=$S/noise/margins.json
if [ -s "$M" ]; then
    $PY - "$M" <<'EOF' || bad "the margins file is not the full noise check's"
import json, sys
r = json.load(open(sys.argv[1]))
p = r["plan"]
assert r["quick"] is False and r["worlds"] == 18 and (p["n_fit"], p["n_read"], p["boxes"]) == (1121, 431, 8)
assert set(r["margins"]) == {"R1", "R2", "R3"}
EOF
    [ "$(sha "$M" | cut -c1-12)" = 873f90862f66 ] || bad "the margins file is not the one amendment A1 rests on (873f90862f66)"
    grep -q "margins.json $(sha "$M" | cut -c1-12)" "$S/NOTES.md" || bad "NOTES.md does not record this margins file"
    grep -q "^#### Amendment A1 (19 Dec, written before any ADNI read)" "$S/NOTES.md" || bad "NOTES.md does not record amendment A1"
else
    bad "no margins file from the full noise check ($M)"
fi
echo "checks here done"

# the cluster
there=$(remote "cd $R && sha256sum adni/stage212/parcels212.npz adni/stage218/exports/s{42,1,2}_160k.npz adni_bank.py \
    stage156/{region_adni,crop_gate,read_map}.py stage212/score212.py stage213/score213.py stage223/score223.py \
    stage254/core254.py 2>&1 || true")
while read -r file here; do
    got=$(awk -v f="$file" '$2 == f {print $1}' <<< "$there")
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd), as for stages 190 to 257
    [ "$file" = stage156/region_adni.py ] && [ "$got" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    case "$here" in
    sha:*) [ "$got" = "${here#sha:}" ] || bad "the cluster's $file is not the file stage 257 read" ;;
    *) [ -n "$got" ] && [ "$got" = "$(sha "$here")" ] || bad "the cluster's $file is not the PC's" ;;
    esac
done <<LIST
adni/stage212/parcels212.npz sha:9d7f0db991398fbe1ac36798ebb1420d693f987ba123fabb3429bed405adc4c6
adni/stage218/exports/s42_160k.npz sha:abfed378303b74577e3548c3d5bea11e500b265057781d3abd88ff9eb4e1ad08
adni/stage218/exports/s1_160k.npz sha:ceaa250c17331f17f21e39d9bb1a7434eb92812ff343d1af12d22916c18265f5
adni/stage218/exports/s2_160k.npz sha:6d1315225163b00b33311a7595a3b20ec409ef22d5e9c5fb4a52da6cc8d63c24
adni_bank.py $D/adni_bank.py
$(for m in region_adni crop_gate read_map; do echo "stage156/$m.py $D/causal/stage156/$m.py"; done)
$(for m in stage212/score212 stage213/score213 stage223/score223 stage254/core254; do echo "$m.py $D/causal/$m.py"; done)
LIST
need="bank_n4_96/bank_meta.json"
for split in train val test; do for k in t1 flair ids; do need="$need bank_n4_96/${split}_$k.npy"; done; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || bad "missing on the cluster: $missing"
if jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1"); then
    ! grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" || bad "a $JOB job already exists"
else
    bad "runai cannot list jobs (log in on $HOST with runai login?): $(tail -1 <<< "$jobs")"
fi
taken=$(remote "cd $R && ls -d logs/$LOG adni/stage261/score.json adni/stage261/rules.txt 2> /dev/null || true")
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
run remote "mkdir -p $R/stage261"
for f in core261.py score261.py job_s261.sh; do copy "$S/$f" "stage261/$f"; done
copy "$M" stage261/margins.json
cmd="cd $REPO && bash $D/stage261/job_s261.sh >> $D/logs/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "submitted $JOB (log $D/logs/$LOG)"
mkdir -p "$S/run"; setsid nohup bash "$S/wait_s261.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
echo "wait_s261.sh started (PID in $S/run/wait.pid)"
