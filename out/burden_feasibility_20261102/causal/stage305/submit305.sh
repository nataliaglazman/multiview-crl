#!/bin/bash
# Stage 305 submission (rules: causal/stage305/NOTES.md). Only after the user's OK. Checks everything, copies this stage's
# scripts and the parcel map to the checkout's stage305/, submits twelve V100 jobs (one seed, four parcels each, 8 CPU
# cores; A100 nodes and h1-h3 excluded, as in stages 267 and 288), and starts wait305.sh.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage305/submit305.sh      # checks only; prints what it would do
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102 S=out/burden_feasibility_20261102/causal/stage305
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
DRY=${DRY:-0}
EXCLUDE=""
for n in dgxa100-a dgxa100-b dgxa100-c dgxa100-d h1 h2 h3; do EXCLUDE="$EXCLUDE --exclude-node $n"; done
FILES="region305.py curve305.py score305.py job_train.sh job_score.sh geo16.npz"
run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
for f in region305.py:job_train.sh score305.py:job_score.sh; do
    grep -q "stage305/${f%%:*}:$(sha "$S/${f%%:*}") " "$S/${f##*:}" || refuse "${f##*:} does not name this ${f%%:*}"
done
want="CHECKED"; for f in $FILES; do want="$want $f $(sha "$S/$f")"; done
grep -qxF "$want" "$S/checks.txt" || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
theirs=$(remote "cd $R && sha256sum stage301/warm.py stage301/run_resumable.sh stage301/resume301.py stage228/warm.py \
    stage228/export228.py warm.py code_audit.py stage90/adni_width.py stage281/core281.py stage260/score260.py \
    stage260/seeds260.py stage288/score288.py stage222/memorisation.py stage222/seed_stability.py stage187/own_parts.py \
    stage187/adni_anchors.py stage187/shared_measures.py stage187/width.py reference/flags.txt \
    | awk '{print \$2, substr(\$1, 1, 12)}'")
while read -r f h; do
    [ "$(awk -v f="$f" '$1 == f {print $2}' <<< "$theirs")" = "$h" ] || refuse "the cluster's $f is not $h"
done <<< "$(cat "$S/cluster_files.txt")"
echo "the cluster's reused files are the expected ones ($(wc -l < "$S/cluster_files.txt"))"
remote "cd $R && test ! -e stage305 && test ! -e adni/stage305 && test ! -e stage90/warm.py && ! ls adni/runs adni/logs | grep -q _geo16_" \
    || refuse "stage305/, adni/stage305/ or a _geo16_ run exists on the cluster, or stage90/warm.py does"
crc=$(remote "unzip -v $R/adni/stage156/work/parcels.npz" | awk '$NF == "GEO16.npy" {print $(NF - 1)}')
[ "$crc" = "$(unzip -v "$S/geo16.npz" | awk '$NF == "GEO16.npy" {print $(NF - 1)}')" ] || refuse "geo16.npz is not the cluster's GEO16 ($crc)"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for x in train val test; do need="$need bank_n4_96/${x}_t1.npy bank_n4_96/${x}_flair.npy bank_n4_96/${x}_ids.npy"; done
for s in 42:8 1:16 2:8; do need="$need stage175/ae96_u512_s${s%%:*}/trained.npz stage256/exports/s${s%%:*}.npz
    stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s${s%%:*}_step${s##*:}k.npz"; done
missing=$(remote "cd $R/adni && for f in $(echo $need); do test -e \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
echo "GEO16 is stage 156's; the bank, tables and reference codes are there; no stage 305 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'Workload' <<< "$jobs" || refuse "runai's job list did not come back"
grep -q 'burden-s305-' <<< "$jobs" && refuse "a burden-s305 job exists"
echo "checks passed"
run remote "mkdir -p $R/stage305 $R/adni/stage305 $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage305/$f"
    [ "$DRY" = 1 ] || [ "$(remote "sha256sum $R/stage305/$f" | cut -c1-12)" = "$(sha "$S/$f")" ] || refuse "$f was not copied whole"
done
for s in 42 1 2; do
    for group in "a g00 g01 g02 g03" "b g04 g05 g06 g07" "c g08 g09 g10 g11" "d g12 g13 g14 g15"; do
        name=burden-s305-s$s-${group%% *}
        cmd="cd $REPO && bash $D/stage305/job_train.sh $s ${group#* } >> $D/adni/logs/stage305_s${s}_${group%% *}.log 2>&1"
        run remote "runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
            --run-as-user --large-shm $EXCLUDE --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
            --cpu-memory-request 48G --cpu-memory-limit 96G --host-path path=/nfs,mount=/nfs,readwrite \
            --command -- bash -c \"$cmd\""
    done
done
if [ "$DRY" != 1 ]; then
    cd "$S"
    setsid nohup bash -c "$(cat wait305.sh)" > wait.log 2>&1 < /dev/null &
    echo $! > wait.pid
    echo "submitted twelve jobs; wait305.sh (PID $(cat wait.pid)) is watching, log $S/wait.log"
fi
