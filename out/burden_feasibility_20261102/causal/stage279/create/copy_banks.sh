#!/bin/bash
# Stage 279: copies this stage's banks from the PC to CREATE's scratch, then compares the sha256 of every file on both
# sides and, only when all match, writes READY279.json in the bank's folder there (job.sbatch refuses a bank without
# it). Synthetic data only. CREATE is reached through the lasting connection (ControlPath below). A bank whose gates
# have not passed (causal/stage279/gates.json) is refused; a folder that already exists on CREATE is not overwritten,
# only checked. DRY=1 prints what would be copied.
#   bash causal/stage279/create/copy_banks.sh LETTER...      (m: the main bank's two missing training residual arrays)
set -uo pipefail
cd "$(dirname "$0")/../../.."
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl/out/burden_feasibility_20261102
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=60 -o ControlPath="$CM" create "$1"; }
for letter in "$@"; do
    if [ "$letter" = m ]; then
        # arm M (amendment A2): CREATE's main bank lacks the two training residual arrays (stage 275 trained without
        # them). Only files missing there are copied; nothing is overwritten; then ten files' checksums are compared.
        bank=bank_causal_nofield_fixedpos
        files="train_t1_04 train_flair train_t1_04_res train_flair_res test_t1_04 test_flair test_t1_04_res test_flair_res train_zc test_zc"
        missing=$(dst "cd $T/$bank && for f in $files; do [ -e \$f.npy ] || echo \$f.npy; done")
        if [ "${DRY:-0}" = 1 ]; then
            echo "+ copy the main bank's files missing on CREATE (${missing:-none}) and compare ten checksums"
            continue
        fi
        for f in $missing; do
            echo "$(date '+%F %T') copying $bank/$f"
            dst "cat > $T/$bank/$f.part && mv -n $T/$bank/$f.part $T/$bank/$f" < "$bank/$f" || { echo "FAILED: the copy of $f"; exit 1; }
        done
        here=$(cd "$bank" && for f in $files; do sha256sum "$f.npy"; done)
        there=$(dst "cd $T/$bank && for f in $files; do sha256sum \$f.npy; done")
        [ "$here" = "$there" ] || { echo "$(date '+%F %T') the main bank: DIFFERENT"; diff <(echo "$here") <(echo "$there") | head -6; exit 1; }
        echo "$(date '+%F %T') the main bank: IDENTICAL on both sides (ten files)"
        continue
    fi
    bank=bank_causal_nofield_fixedpos_s279$letter
    "$PY" -I -c "import json, sys; sys.exit(0 if json.load(open('causal/stage279/gates.json')).get('$letter', {}).get('passes') else 1)" \
        || { echo "STOP: bank $letter has not passed its gates (causal/stage279/gates.json)"; exit 1; }
    n=$(find "$bank" -type f | wc -l)
    [ "$n" = 25 ] || { echo "STOP: $bank holds $n files, not 25 (scans, residuals, bases, latents, bank279.json)"; exit 1; }
    if [ "${DRY:-0}" = 1 ]; then
        echo "+ copy $bank ($(du -sh "$bank" | cut -f1), $n files) to create:$T/ and compare checksums"
        continue
    fi
    if dst "test -e $T/$bank"; then
        echo "$(date '+%F %T') $bank is already on CREATE: only comparing"
    else
        echo "$(date '+%F %T') copying $bank ($(du -sh "$bank" | cut -f1))"
        tar cf - "$bank" | dst "tar xf - -C $T" || { echo "FAILED: the copy of $bank"; exit 1; }
    fi
    here=$(find "$bank" -type f ! -name READY279.json | LC_ALL=C sort | xargs sha256sum)
    there=$(dst "cd $T && find $bank -type f ! -name READY279.json | LC_ALL=C sort | xargs sha256sum")
    if [ -n "$here" ] && [ "$here" = "$there" ]; then
        dst "cd $T && printf '{\"stage\": 279, \"bank\": \"%s\", \"files\": %s, \"checked\": \"%s\"}\n' $letter $n \"\$(date '+%F %T')\" > $bank/READY279.json"
        echo "$(date '+%F %T') $bank: IDENTICAL on both sides ($n files); READY279.json written"
    else
        echo "$(date '+%F %T') $bank: DIFFERENT"
        diff <(echo "$here") <(echo "$there") | head -6
        exit 1
    fi
done
