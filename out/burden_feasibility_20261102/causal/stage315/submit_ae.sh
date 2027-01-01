#!/bin/bash
# Stage 315: submits the nine runs of the matching autoencoders at 256, 128 and 64 units (rules in causal/stage315/NOTES.md,
# written before any run; the user's OK of 22 Dec: "let's also train the matching autoencoders at 256, 128 and 64 if they
# don't exist"). Checks everything first, copies the job into the checkout's stage315/, submits burden-s315-p{256,128,64}-
# s{42,1,2} to the V100s, the kind of card their contrastive twins run on. Stage 313's submit_rebuild.sh, adapted.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage315/submit_ae.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage315
EXCLUDE=""
for n in dgxa100-a dgxa100-b dgxa100-c dgxa100-d h1 h2 h3; do EXCLUDE="$EXCLUDE --exclude-node $n"; done
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*" | tr -s ' '; else "$@"; fi; }
bash -n $S/job_ae.sh
[ -s $S/NOTES.md ] || { echo "no rules"; exit 1; }
for u in 64 256; do grep -q "TRIAL FINISHED" $S/trial_$u.log && grep -q "interrupted run equals the whole run: True" $S/trial_$u.log || { echo "the trial at $u units has not passed"; exit 1; }; done
[ $S/trial_64.log -nt $S/job_ae.sh ] || { echo "job_ae.sh is newer than its trial"; exit 1; }
remote "bash -s" > /tmp/s315_remote.$$ <<REMOTE
cd $R
for f in stage313/warm.py stage313/stop313.py stage276/warm.py stage276/export276.py stage90/adni_width.py reference/flags.txt code_audit.py; do echo "sha \$f \$(sha256sum \$f | cut -c1-12)"; done
for sp in train val test; do for k in t1 flair ids; do test -e adni/bank_n4_192/\${sp}_\$k.npy || echo "missing bank \$sp \$k"; done; done
test -e stage90/warm.py && echo "missing: stage90/warm.py exists"
ls adni/runs adni/logs | grep -E "n4_192.*_c(256|128|64)_.*_aerecon5_" | sed "s/^/exists /"
ls -d stage315 adni/stage315 2>/dev/null | sed "s/^/exists /"
for u in 256 128 64; do head -1 adni/logs/adni_n4_192_codebatch_predict0_c\${u}_20k_j3_aeenc5_scanonly_s42.log | cut -c1-900 | sed "s/^/twin \$u /"; done
runai training standard list --project nglazman 2>&1 | grep -i -E "burden-s315|authentication failed|expired|runai login" | sed "s/^/runai /"
echo end
REMOTE
got=$(cat /tmp/s315_remote.$$); rm -f /tmp/s315_remote.$$
grep -q '^end$' <<< "$got" || { echo "the remote check did not finish"; exit 1; }
while read -r _ f h; do grep -q "^sha $f $h$" <<< "$got" || { echo "the cluster's $f is not $h"; exit 1; }; done < <(grep '^check \$D/' $S/job_ae.sh | sed 's,\$D/,,')
for f in reference/flags.txt code_audit.py; do grep -q "^sha $f $(sha256sum $D/$f | cut -c1-12)$" <<< "$got" || { echo "the cluster's $f is another one"; exit 1; }; done
if grep -E '^(missing|exists|runai)' <<< "$got"; then echo "REFUSED: see above"; exit 1; fi
# Each run's command against its contrastive twin's own log: the same but for the loss and the memory option.
flags() { tr -s ' \n' ' ' | sed -E 's/ --seed ("\$SEED"|[0-9]+)//; s/ --recon-only --one-scan-type-at-a-time//; s/^ //; s/ $//'; }
for u in 256 128 64; do
    twin=$(grep "^twin $u " <<< "$got" | sed -E 's/.* cold 20000 2000 //' | flags)
    mine=$(sed -n '/^FLAGS=(/,/)$/p' $S/job_ae.sh | sed -E "s/^FLAGS=\(//; s/\)$//; s/\"\\\$UNITS\"/$u/" | flags)
    [ -n "$twin" ] && [ "$(tr ' ' '\n' <<< "$twin" | sort)" = "$(tr ' ' '\n' <<< "$mine" | sort)" ] || { echo "not its twin's flags at $u units:"; echo "twin $twin"; echo "mine $mine"; exit 1; }
    echo "$u units: the contrastive twin's flags, then --recon-only --one-scan-type-at-a-time"
done
echo "checks passed"
run remote "mkdir -p $R/stage315 $R/adni/stage315/logs $R/adni/logs"
run scp -q -o BatchMode=yes "$S/job_ae.sh" "$HOST:$R/stage315/job_ae.sh"
[ "${DRY:-0}" = 1 ] || [ "$(sha256sum $S/job_ae.sh | cut -c1-64)" = "$(remote "sha256sum $R/stage315/job_ae.sh" | cut -c1-64)" ] || { echo "job_ae.sh was not copied whole"; exit 1; }
for s in 42 1 2; do for u in 64 128 256; do
    cmd="cd $REPO && bash $D/stage315/job_ae.sh $u $s >> $D/adni/logs/stage315_P${u}_s$s.log 2>&1"
    run remote "runai training standard submit burden-s315-p$u-s$s --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done; done
echo "$(date '+%F %T') autoencoder runs: ${DRY:+dry run, nothing }submitted"
