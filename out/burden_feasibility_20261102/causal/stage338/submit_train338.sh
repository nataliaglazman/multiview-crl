#!/bin/bash
# Stage 338: submits the six new training runs. Natalia chose "Yes, train the six runs" on 25 Dec 2026 (seeds 3, 4 and 5, contrastive
# and autoencoder). V100s only, the kind of card the old runs had. Checks everything first.   DRY=1 for the checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage338
EXCLUDE=""
for n in dgxa100-a dgxa100-b dgxa100-c dgxa100-d h1 h2 h3; do EXCLUDE="$EXCLUDE --exclude-node $n"; done
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*" | tr -s ' '; else "$@"; fi; }
bash -n $S/job_train338.sh; bash -n $S/export338.sh
got=$(remote "bash -s" <<REMOTE
cd $R
grep '^check ' <<'PINS' | sed 's,^check \$D/,,' | while read -r p h; do [ "\$(sha256sum \$p | cut -c1-12)" = \$h ] || echo "wrong \$p"; done
$(grep '^check \$D' $S/job_train338.sh)
PINS
for f in reference/flags.txt code_audit.py; do echo "sha \$f \$(sha256sum \$f | cut -c1-12)"; done
for sp in train val test; do for k in t1 flair ids; do test -e adni/bank_n4_192/\${sp}_\$k.npy || echo "missing bank \$sp \$k"; done; done
test -e stage90/warm.py && echo "missing: stage90/warm.py exists"
ls adni/runs adni/logs | grep -E "^adni_n4_192_codebatch_predict0_c512_20k_j3_ae(enc|recon)5_scanonly_s[345]([^0-9]|\$)" | sed "s/^/exists /"
for a in enc recon; do head -1 adni/logs/adni_n4_192_codebatch_predict0_c512_20k_j3_ae\${a}5_scanonly_s42.log | sed "s/^/\$a /"; done
runai training standard list --project nglazman 2>&1 | grep -i -E "burden-s338-[rp]|authentication failed|expired|runai login" | sed "s/^/runai /"
echo end
REMOTE
)
grep -q '^end$' <<< "$got" || { echo "the remote check did not finish"; exit 1; }
if grep -E '^(wrong|missing|exists|runai)' <<< "$got"; then echo "REFUSED: see above"; exit 1; fi
for f in reference/flags.txt code_audit.py; do grep -q "^sha $f $(sha256sum $D/$f | cut -c1-12)$" <<< "$got" || { echo "the cluster's $f is another one"; exit 1; }; done
# The same commands as the old runs', but for the seed.
norm() { sed -E 's/.* cold 20000 2000 //; s/ --seed ("\$SEED"|[0-9]+)//' | tr -s ' \n' '\n\n' | grep . | sort; }
mine=$(sed -n '/^FLAGS=(/,/)$/p' $S/job_train338.sh | sed -E 's/^FLAGS=\(//; s/\)$//' | norm)
[ "$(grep '^enc ' <<< "$got" | norm)" = "$mine" ] || { echo "not the old contrastive flags"; exit 1; }
[ "$(grep '^recon ' <<< "$got" | norm)" = "$(printf '%s\n--recon-only\n--one-scan-type-at-a-time\n' "$mine" | sort)" ] || { echo "not the old autoencoder flags"; exit 1; }
echo "the flags are the old runs', but for the seed; checks passed"
run remote "mkdir -p $R/stage338 $R/adni/stage338/logs $R/adni/logs"
for f in job_train338.sh export338.sh; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage338/$f"
    [ "${DRY:-0}" = 1 ] || [ "$(sha256sum $S/$f | cut -c1-64)" = "$(remote "sha256sum $R/stage338/$f" | cut -c1-64)" ] || { echo "$f was not copied whole"; exit 1; }
done
for s in 3 4 5; do for arm in R P; do
    cmd="cd $REPO && bash $D/stage338/job_train338.sh $arm $s >> $D/adni/logs/stage338_${arm}_s$s.log 2>&1"
    run remote "runai training standard submit burden-s338-${arm,,}-s$s --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done; done
echo "$(date '+%F %T') six runs: ${DRY:+dry run, nothing }submitted"
