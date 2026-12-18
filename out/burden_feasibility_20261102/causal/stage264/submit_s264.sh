#!/bin/bash
# Submits stage 264's one Run:ai job (rules in causal/stage264/NOTES.md), only with the user's OK:
#   bash submit_s264.sh        burden-s264   CPU, 16 cores, no GPU
# Read-only checks first, every problem listed before it stops:
#   here     both parts of test_score264.py passed on this very score264.py;
#   cluster  the six exports and stage 221's report are the files the rules name (sha256); the modules the job imports
#            from stage221/ and stage254/ are the PC's; the cluster's core257.read and W's settings have the digest
#            score264.py pins (the job checks it again); the bank's id files exist; no job, log or result of this stage.
# Then it copies score264.py and job_s264.sh into stage264/ (checksums checked), submits and starts wait_s264.sh. No
# ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage264
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s264
LOG=stage264.log
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
problems=0
bad() { echo "NOT READY: $1"; problems=$((problems + 1)); }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
sha() { sha256sum "$1" 2> /dev/null | cut -c1-64; }

# here
code="score264.py $(sha "$S/score264.py" | cut -c1-12)"
for part in basics standin; do
    grep -q "TEST264 $part PASSES with $code" "$S/test_$part.log" 2> /dev/null \
        || bad "test_score264.py's $part part has not passed on this code ($code)"
done
echo "checks here done"

# the cluster
width="score221 adni_width chart_check holds pool_check bank compress_code code_audit batch_price"
there=$(remote "cd $R && sha256sum adni/stage218/exports/s{42,1,2}_160k.npz adni/stage213/exports/s{42,1,2}_untrained.npz \
    adni/stage221/score.json $(for m in $width; do printf 'stage221/%s.py ' "$m"; done) stage254/core254.py 2>&1 || true")
while read -r file here; do
    got=$(awk -v f="$file" '$2 == f {print $1}' <<< "$there")
    case "$here" in
    sha:*) [ "$got" = "${here#sha:}" ] || bad "the cluster's $file is not the file the rules name" ;;
    *) [ -n "$got" ] && [ "$got" = "$(sha "$here")" ] || bad "the cluster's $file is not the PC's $here" ;;
    esac
done <<LIST
adni/stage218/exports/s42_160k.npz sha:abfed378303b74577e3548c3d5bea11e500b265057781d3abd88ff9eb4e1ad08
adni/stage218/exports/s1_160k.npz sha:ceaa250c17331f17f21e39d9bb1a7434eb92812ff343d1af12d22916c18265f5
adni/stage218/exports/s2_160k.npz sha:6d1315225163b00b33311a7595a3b20ec409ef22d5e9c5fb4a52da6cc8d63c24
adni/stage213/exports/s42_untrained.npz sha:d2e31e63f5e674a480615dffeed6fa95a5091ecf85746a27b8d0b835817239b6
adni/stage213/exports/s1_untrained.npz sha:fa8e159af60edcd0b3e7a5ac0b891519c2e748216af28f3f024611f9eb324f24
adni/stage213/exports/s2_untrained.npz sha:1729a9da3a6094206fb4e7ac2e69589b8dcc3ee78bef3b346211d3b836455441
adni/stage221/score.json sha:4c690819ee144eb2ec851d479a9446a38ebe08538373a041cf7925d5cf1d9561
stage221/score221.py $D/causal/stage221/score221.py
$(for m in adni_width chart_check holds pool_check bank compress_code code_audit batch_price; do echo "stage221/$m.py $D/$m.py"; done)
stage254/core254.py $D/causal/stage254/core254.py
LIST
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if scp -q -o BatchMode=yes "$HOST:$R/stage257/core257.py" "$tmp/core257.py"; then
    dig=$(PYTHONPATH=$D/causal/stage254 $PY - "$tmp/core257.py" "$S/score264.py" <<'EOF' 2>&1 || true
import hashlib, importlib.util, inspect, re, sys
spec = importlib.util.spec_from_file_location("core257", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
text = inspect.getsource(m.read) + repr((m.GAMMAS, m.ALPHAS, m.SCALINGS, m.WEIGHTS, m.SEEN, m.GRID_END, m.MIN_FITS))
pinned = re.search(r'^READER_SHA = "([0-9a-f]{64})"', open(sys.argv[2]).read(), re.M).group(1)
print("same" if hashlib.sha256(text.encode()).hexdigest() == pinned else "differs")
EOF
)
    [ "$dig" = same ] || bad "the cluster's core257.read or W's settings are not the ones score264.py pins ($dig)"
else
    bad "cannot copy the cluster's stage257/core257.py to check it"
fi
need=""
for split in train val test; do need="$need bank_n4_96/${split}_ids.npy"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done; test -s $REPO/data/cluster_batches.py || echo data/cluster_batches.py")
[ -z "$missing" ] || bad "missing on the cluster: $missing"
if jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1"); then
    ! grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" || bad "a $JOB job already exists"
else
    bad "runai cannot list jobs (log in on $HOST with runai login?): $(tail -1 <<< "$jobs")"
fi
taken=$(remote "cd $R && ls -d logs/$LOG adni/stage264/score.json adni/stage264/rules.txt 2> /dev/null || true")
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
run remote "mkdir -p $R/stage264"
for f in score264.py job_s264.sh; do copy "$S/$f" "stage264/$f"; done
cmd="cd $REPO && bash $D/stage264/job_s264.sh >> $D/logs/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 16 --cpu-memory-request 32G --cpu-memory-limit 64G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "submitted $JOB (log $D/logs/$LOG)"
mkdir -p "$S/run"; setsid nohup bash "$S/wait_s264.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
echo "wait_s264.sh started (PID in $S/run/wait.pid)"
