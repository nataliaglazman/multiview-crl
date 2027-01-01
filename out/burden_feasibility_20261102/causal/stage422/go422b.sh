#!/bin/bash
# Stage 422 part A, second set (the same tissue cut as before, cut422.py): waits for cut422.py, sets my first set aside, copies the new FLAIRs and the code to the cluster, sends ONE CPU job, waits for it, brings back group results. Runs on the PC.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102 W=/nfs/home/nglazman/data JOB=burden-s422-build2
SRC=/data/natalia/ADNI_flair_on_t1_once_cut
far() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@" < /dev/null; }
say() { echo "$(date '+%F %T') $*"; }
die() { say "GO FAILED: $*"; exit 1; }
pid=$(cat cut422.pid)
while kill -0 "$pid" 2> /dev/null; do sleep 20; done
grep -q "CUT422 DONE" cut422.log || die "cut422.py stopped early"
python3 -c "import json; s = json.load(open('cut_summary.json')); raise SystemExit(s['people'] != 1740 or s['cut'] != 1738)" || die "more than 5% failed or people missing"
say "placed; copying"
first=$(cat go422.pid); while kill -0 "$first" 2> /dev/null; do sleep 20; done   # the first set's checks are in
far "cd $R/$D/adni && test ! -e bank_n4_192_aligned_filled && mv bank_n4_192_aligned bank_n4_192_aligned_filled && mv stage422 stage422_filled" || die "could not set the first set aside"
mv back first_set/back
far "test ! -e $R/$D/adni/bank_n4_192_aligned && test ! -e $R/$D/adni/stage422" || die "the set or its folder is there already"
(cd "$SRC" && find . -path '*/t2/*.nii.gz' ! -name '*.part.nii.gz' -type f | sort) > files2.list
rsync -a --files-from=files2.list "$SRC/" "$HOST:$W/ADNI_flair_on_t1_once_cut/" || die "copy"
here=$PWD; (cd "$SRC" && xargs -d '\n' sha256sum < "$here/files2.list" | sort -k 2) > files2.sha256
ssh -o BatchMode=yes "$HOST" "cd $W/ADNI_flair_on_t1_once_cut && sha256sum -c --quiet - && echo SAME" < files2.sha256 | tail -n 1 | grep -qx SAME || die "a copied file differs"
say "$(wc -l < files2.list) files copied, checksums equal"
far "mkdir -p $R/$D/stage422" && scp -q -o BatchMode=yes coreg224.py build422.py agree422.py job_build422.sh build.sha256 "$HOST:$R/$D/stage422/" || die "code"
far "cd $R/$D/stage422 && sha256sum -c --quiet build.sha256" || die "code differs"
jobs=$(far "runai training standard list --project nglazman --page-size 200 2>&1") || die "runai cannot list jobs: $(tail -n 1 <<< "$jobs")"
grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" && die "$JOB is there already"
far "runai training standard submit $JOB --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 80G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite \
    --command -- bash -c \"cd $R && bash $D/stage422/job_build422.sh >> $D/logs/stage422_build2.log 2>&1\"" || die "submit"
say "sent $JOB"
until out=$(far "grep -E 'JOB (DONE|FAILED)' $R/$D/logs/stage422_build2.log") && [ -n "$out" ]; do sleep 60; done
mkdir -p back; scp -q -o BatchMode=yes "$HOST:$R/$D/adni/stage422/*.json" back/
say "$out"
