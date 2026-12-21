#!/bin/bash
# Stage 295: copies this stage's banks from the PC to the Run:ai checkout, then compares the sha256 of every file on
# both sides and, only when all match, writes READY295.json in the bank's folder there (job.sh refuses a bank without
# it). Synthetic data only. A bank whose gates have not passed (causal/stage295/gates.json) is refused; a folder
# that already exists on the cluster is not overwritten, only checked. DRY=1 prints what would be copied.
#   bash causal/stage295/runai/copy_banks.sh LETTER...        (from out/burden_feasibility_20261102)
set -uo pipefail
cd "$(dirname "$0")/../../.."
HOST=${HOST:-aicheadnode}
T=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=60 "$HOST" "$1"; }
for letter in "$@"; do
    bank=bank_causal_nofield_fixedpos_s295$letter
    "$PY" -I -c "import json, sys; sys.exit(0 if json.load(open('causal/stage295/gates.json')).get('$letter', {}).get('passes') else 1)" \
        || { echo "STOP: bank $letter has not passed its gates (causal/stage295/gates.json)"; exit 1; }
    n=$(find "$bank" -type f | wc -l)
    [ "$n" = 25 ] || { echo "STOP: $bank holds $n files, not 25 (scans, residuals, bases, latents, bank279.json)"; exit 1; }
    if [ "${DRY:-0}" = 1 ]; then
        echo "+ copy $bank ($(du -sh "$bank" | cut -f1), $n files) to $HOST:$T/ and compare checksums"
        continue
    fi
    if dst "test -e $T/$bank"; then
        echo "$(date '+%F %T') $bank is already on the cluster: only comparing"
    else
        echo "$(date '+%F %T') copying $bank ($(du -sh "$bank" | cut -f1))"
        tar cf - "$bank" | dst "tar xf - -C $T" || { echo "FAILED: the copy of $bank"; exit 1; }
    fi
    here=$(find "$bank" -type f ! -name READY295.json | LC_ALL=C sort | xargs sha256sum)
    there=$(dst "cd $T && find $bank -type f ! -name READY295.json | LC_ALL=C sort | xargs sha256sum")
    if [ -n "$here" ] && [ "$here" = "$there" ]; then
        dst "cd $T && printf '{\"stage\": 295, \"bank\": \"%s\", \"files\": %s, \"checked\": \"%s\"}\n' $letter $n \"\$(date '+%F %T')\" > $bank/READY295.json"
        echo "$(date '+%F %T') $bank: IDENTICAL on both sides ($n files); READY295.json written"
    else
        echo "$(date '+%F %T') $bank: DIFFERENT"
        diff <(echo "$here") <(echo "$there") | head -6
        exit 1
    fi
done
