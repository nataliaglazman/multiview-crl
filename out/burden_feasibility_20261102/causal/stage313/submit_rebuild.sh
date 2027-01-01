#!/bin/bash
# Stage 313: submits the three runs of P1, the matching 1 mm autoencoder (rules in causal/stage313/NOTES.md, written before
# any run; the user's OK of 22 Dec: "okay let's train the matching 512 autonecoder and also ..."). Only once
# check_copy313.txt passes for this trainer copy (gate C). Checks everything first, copies the trainer copy, the job and the
# stopping rule into the checkout's stage313/, submits three V100 jobs (burden-s313-p1-s{42,1,2}), the kind of card R1 had.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage313/submit_rebuild.sh      # checks only
# submit_width.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage313
EXCLUDE=""
for n in dgxa100-a dgxa100-b dgxa100-c dgxa100-d h1 h2 h3; do EXCLUDE="$EXCLUDE --exclude-node $n"; done
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*" | tr -s ' '; else "$@"; fi; }
bash -n $S/job_rebuild.sh
for f in stop313.py warm.py; do
    grep -q "stage313/$f $(sha256sum $S/$f | cut -c1-12)$" $S/job_rebuild.sh || { echo "job_rebuild.sh does not name this $f"; exit 1; }
done
grep -q "^CHECK COPY 313 PASSES" $S/check_copy313.txt && [ $S/check_copy313.txt -nt $S/warm.py ] || { echo "gate C has not passed for this warm.py"; exit 1; }
[ -s $S/NOTES.md ] || { echo "no rules"; exit 1; }
# One remote call: checksums, inputs, no earlier run, and the first line of R1's own training log.
remote "bash -s" > /tmp/s313_remote.$$ <<REMOTE
cd $R
for f in stage276/warm.py stage276/export276.py stage90/adni_width.py reference/flags.txt code_audit.py; do echo "sha \$f \$(sha256sum \$f | cut -c1-12)"; done
for sp in train val test; do for k in t1 flair ids; do test -e adni/bank_n4_192/\${sp}_\$k.npy || echo "missing bank \$sp \$k"; done; done
test -e stage90/warm.py && echo "missing: stage90/warm.py exists"
ls adni/runs adni/logs | grep -E "_aerecon5_" | sed "s/^/exists /"
ls stage313/warm.py stage313/job_rebuild.sh 2>/dev/null | sed "s/^/exists /"
echo "stop \$(sha256sum stage313/stop313.py | cut -c1-12)"
head -1 adni/logs/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42.log | cut -c1-900 | sed "s/^/R1 /"
runai training standard list --project nglazman 2>&1 | grep -i -E "burden-s313-p1|authentication failed|expired|runai login" | sed "s/^/runai /"
echo end
REMOTE
got=$(cat /tmp/s313_remote.$$); rm -f /tmp/s313_remote.$$
grep -q '^end$' <<< "$got" || { echo "the remote check did not finish"; exit 1; }
for want in "stage276/warm.py 7722db0a2a5e" "stage276/export276.py 1e1537ea7743" "stage90/adni_width.py 04369a9e05ec" \
    "reference/flags.txt $(sha256sum $D/reference/flags.txt | cut -c1-12)" "code_audit.py $(sha256sum $D/code_audit.py | cut -c1-12)"; do
    grep -q "^sha $want$" <<< "$got" || { echo "the cluster's ${want% *} is not ${want#* }"; exit 1; }
done
if grep -E '^(missing|exists|runai)' <<< "$got"; then echo "REFUSED: see above"; exit 1; fi
grep -q "^stop $(sha256sum $S/stop313.py | cut -c1-12)$" <<< "$got" || { echo "the cluster's stop313.py is another one"; exit 1; }
# The same command as R1's, but for the loss and the memory option: R1's log against this job's flags.
flags() { tr -s ' \n' ' ' | sed -E 's/ --seed ("\$SEED"|[0-9]+)//; s/ --recon-only --one-scan-type-at-a-time//; s/^ //; s/ $//'; }
r1=$(grep '^R1 ' <<< "$got" | sed -E 's/.* cold 20000 2000 //' | flags)
mine=$(sed -n '/^FLAGS=(/,/)$/p' $S/job_rebuild.sh | sed -E 's/^FLAGS=\(//; s/\)$//' | flags)
[ "$(tr ' ' '\n' <<< "$r1" | sort)" = "$(tr ' ' '\n' <<< "$mine" | sort)" ] || { echo "not R1's flags:"; echo "R1   $r1"; echo "mine $mine"; exit 1; }
echo "R1's flags, then --recon-only --one-scan-type-at-a-time: $mine"
echo "checks passed"
run remote "mkdir -p $R/stage313 $R/adni/stage313/logs $R/adni/logs"
for f in job_rebuild.sh warm.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage313/$f"
    [ "${DRY:-0}" = 1 ] || [ "$(sha256sum $S/$f | cut -c1-64)" = "$(remote "sha256sum $R/stage313/$f" | cut -c1-64)" ] || { echo "$f was not copied whole"; exit 1; }
done
for s in 42 1 2; do
    cmd="cd $REPO && bash $D/stage313/job_rebuild.sh $s >> $D/adni/logs/stage313_P1_s$s.log 2>&1"
    run remote "runai training standard submit burden-s313-p1-s$s --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
echo "$(date '+%F %T') autoencoder runs: ${DRY:+dry run, nothing }submitted"
