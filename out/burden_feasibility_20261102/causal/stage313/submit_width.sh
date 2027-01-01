#!/bin/bash
# Stage 313: submits the nine contrastive width runs (rules in causal/stage313/NOTES.md, written before any run; the user's
# OK of 22 Dec: "okay let's train the matching 512 autonecoder and also the second contrastive model at decreasing widths
# (256, 128, 64)"). Checks everything first, copies the job and the stopping rule into the checkout's stage313/, submits
# nine V100 jobs (burden-s313-r{256,128,64}-s{42,1,2}; the A100 nodes and h1-h3 excluded, as for R1).
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage313/submit_width.sh      # checks only
# Stage 276's submit_s276.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage313
WIDTHS="256 128 64"
EXCLUDE=""
for n in dgxa100-a dgxa100-b dgxa100-c dgxa100-d h1 h2 h3; do EXCLUDE="$EXCLUDE --exclude-node $n"; done
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*" | tr -s ' '; else "$@"; fi; }
bash -n $S/job_width.sh
grep -q "stop313.py $(sha256sum $S/stop313.py | cut -c1-12)$" $S/job_width.sh || { echo "job_width.sh does not name this stop313.py"; exit 1; }
[ -s $S/NOTES.md ] || { echo "no rules"; exit 1; }
# One remote call: checksums, inputs, no earlier run, and the first line of R1's own training log.
remote "bash -s" > /tmp/s313_remote.$$ <<REMOTE
cd $R
for f in stage276/warm.py stage276/export276.py stage90/adni_width.py reference/flags.txt code_audit.py; do echo "sha \$f \$(sha256sum \$f | cut -c1-12)"; done
for sp in train val test; do for k in t1 flair ids; do test -e adni/bank_n4_192/\${sp}_\$k.npy || echo "missing bank \$sp \$k"; done; done
test -e stage90/warm.py && echo "missing: stage90/warm.py exists"
ls adni/runs adni/logs | grep -E "_c(256|128|64)_20k_j3_aeenc5" | sed "s/^/exists /"
ls -d stage313 adni/stage313 2>/dev/null | sed "s/^/exists /"
head -1 adni/logs/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42.log | cut -c1-900 | sed "s/^/R1 /"
runai training standard list --project nglazman 2>&1 | grep -i -E "burden-s313|authentication failed|expired|runai login" | sed "s/^/runai /"
echo end
REMOTE
got=$(cat /tmp/s313_remote.$$); rm -f /tmp/s313_remote.$$
grep -q '^end$' <<< "$got" || { echo "the remote check did not finish"; exit 1; }
for want in "stage276/warm.py 7722db0a2a5e" "stage276/export276.py 1e1537ea7743" "stage90/adni_width.py 04369a9e05ec" \
    "reference/flags.txt $(sha256sum $D/reference/flags.txt | cut -c1-12)" "code_audit.py $(sha256sum $D/code_audit.py | cut -c1-12)"; do
    grep -q "^sha $want$" <<< "$got" || { echo "the cluster's ${want% *} is not ${want#* }"; exit 1; }
done
if grep -E '^(missing|exists|runai)' <<< "$got"; then echo "REFUSED: see above"; exit 1; fi
# The same command as R1's, but for the width: R1's log against this job's flags.
flags() { tr -s ' \n' ' ' | sed -E 's/ --seed .*//; s/--content-units "?[^ "]+"?/--content-units W/; s/^ //; s/ $//'; }
r1=$(grep '^R1 ' <<< "$got" | sed -E 's/.* cold 20000 2000 //' | flags)
mine=$(sed -n '/^FLAGS=(/,/)$/p' $S/job_width.sh | sed -E 's/^FLAGS=\(//; s/\)$//' | flags)
[ "$(tr ' ' '\n' <<< "$r1" | sort)" = "$(tr ' ' '\n' <<< "$mine" | sort)" ] || { echo "not R1's flags:"; echo "R1   $r1"; echo "mine $mine"; exit 1; }
echo "R1's flags but for the width: $mine"
echo "checks passed"
run remote "mkdir -p $R/stage313 $R/adni/stage313/logs $R/adni/logs"
for f in job_width.sh stop313.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage313/$f"
    [ "${DRY:-0}" = 1 ] || [ "$(sha256sum $S/$f | cut -c1-64)" = "$(remote "sha256sum $R/stage313/$f" | cut -c1-64)" ] || { echo "$f was not copied whole"; exit 1; }
done
for s in 42 1 2; do
    for w in $WIDTHS; do
        cmd="cd $REPO && bash $D/stage313/job_width.sh $w $s >> $D/adni/logs/stage313_R${w}_s$s.log 2>&1"
        run remote "runai training standard submit burden-s313-r$w-s$s --project nglazman \
            --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
            --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
            --cpu-memory-request 64G --cpu-memory-limit 128G \
            --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    done
done
echo "$(date '+%F %T') width runs: ${DRY:+dry run, nothing }submitted"
