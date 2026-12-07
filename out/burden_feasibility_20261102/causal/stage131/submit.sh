#!/bin/bash
# Stage 131 (rules in HANDOFF section 6, written 4 Dec about 17:29, before any result): three Run:ai A100 jobs,
# burden-s131-s42, -s1 and -s2, one seed each of stage 90 C's 20-unit recipe on the 2 mm bank. Run on the PC with the
# user's OK for Run:ai. Read-only checks first:
#   - runai can list jobs (the login is current) and none of the three job names exists;
#   - the run names and stage 131's output folder are new on the cluster;
#   - the cluster's tracked warm.py is the one that trained the 3 mm runs (sha256 69506dc9...), with
#     reference/flags.txt beside it, and stage90/adni_width.py is stage 114's (04369a9e05ec);
#   - the 2 mm bank (images, residuals, IDs), the 3 mm runs, the 3 mm bank's manifest and stage 105's anchors are there.
# Then it copies job.sh, score_codes.py and the pinned adni_anchors.py into the cluster's stage131/ (checksums checked;
# an existing copy must already match), submits, and starts fetch.sh in the background. DRY=1 makes the checks and
# prints the rest.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage131
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
P2=adni_n4_96_codebatch_predict1_c20_20k_j3
P3=adni_codebatch_predict1_c20_20k
SEEDS="42 1 2"
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
WIDTH_SHA=04369a9e05ec
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
for seed in $SEEDS; do
    ! grep -q "burden-s131-s$seed\b" <<< "$jobs" || { echo "a job named burden-s131-s$seed already exists"; exit 1; }
done
remote "! ls $A/runs $A/logs 2> /dev/null | grep -q '^$P2' && test ! -e $A/stage131" \
    || { echo "a stage 131 run, log or output folder already exists on the cluster"; exit 1; }
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || { echo "the cluster's tracked warm.py is not the 3 mm runs' (${there:0:12})"; exit 1; }
width=$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)
[ "$width" = "$WIDTH_SHA" ] || { echo "the cluster's stage90/adni_width.py is not stage 114's ($width)"; exit 1; }
needed="$R/reference/flags.txt $A/stage105/anchors.csv $A/bank_n4_64/manifest.csv"
for split in train val test; do
    needed+=" $A/bank_n4_96/${split}_ids.npy"
    for key in t1 flair; do needed+=" $A/bank_n4_96/${split}_$key.npy $A/bank_n4_96/${split}_${key}_res.npy"; done
done
for seed in $SEEDS; do needed+=" $A/runs/${P3}_s$seed/model.pt $A/runs/${P3}_s$seed/report.json"; done
missing=$(remote "for f in $needed; do test -f \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
echo "tracked warm.py ${there:0:12}, adni_width.py $width; inputs present; checks passed"
copy() {  # SOURCE DEST: copy unless DEST already matches; an existing different DEST stops the submission
    local here there
    here=$(sha256sum "$D/$1" | cut -c1-64)
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs (${there:0:12} vs ${here:0:12})"; exit 1; }
    run remote "mkdir -p $(dirname "$R/$2")"
    run scp -q -o BatchMode=yes "$D/$1" "$HOST:$R/$2"
    if [ "${DRY:-0}" != 1 ]; then
        there=$(remote "sha256sum $R/$2" | cut -c1-64)
        [ "$there" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $2 (${here:0:12})"
    fi
}
for f in job.sh score_codes.py adni_anchors.py; do
    copy "causal/stage131/$f" "stage131/$f"
done
run remote "mkdir -p $A/logs"
for seed in $SEEDS; do
    cmd="cd $REPO && bash $D/stage131/job.sh $seed > $D/adni/logs/stage131_s$seed.log 2>&1"
    run remote "runai training standard submit burden-s131-s$seed --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/fetch.sh" > "$S/fetch.log" 2>&1 &
    echo "submitted burden-s131-s42, -s1 and -s2; fetch.sh is waiting in the background (log $S/fetch.log)"
fi
