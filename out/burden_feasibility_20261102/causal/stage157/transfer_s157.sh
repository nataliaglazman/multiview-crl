#!/bin/bash
# Stage 157 step 3 on CREATE (rules in HANDOFF section 6; the route the user chose 8 Dec, "Use SLURM 80 GB"). Run on
# the PC with the user's OK. Builds CREATE's stage folder, ROOT, laid out as Run:ai's checkout so job_s157c.sh runs
# unchanged:
#   code   the .py files of models, training, data, utils, eval and the lpips shim from Run:ai's checkout, and the
#          pinned files (warm157.py, the tracked warm.py, reference/flags.txt, code_audit.py, batch_price.py,
#          stage90/adni_width.py, stage157/{job_s157c.sh,smoke.py,smoke_read.py}); every file's sha256 compared.
#   bank   the 1 mm bank's 15 arrays (scans, residuals and ID lists of the three splits), each streamed from Run:ai's
#          NFS to CREATE through the PC (a pipe: nothing is written on the PC), then its sha256 compared on both sides.
# Phases: check (read-only: both logins, inputs, CREATE's free quota, no stage folder yet), code, bank. Default: all
# three in order. DRY=1 runs only the checks. Log the bank phase: it takes about an hour.
#   bash causal/stage157/transfer_s157.sh [check|code|bank|all]
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage157
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
ROOT=${ROOT:-/scratch/users/k24058220/stage157/root}
SCRATCH=/scratch/users/k24058220
PHASE=${1:-all}
ra() { ssh -o BatchMode=yes aicheadnode "$@"; }
SHARE="-o BatchMode=yes -o LogLevel=ERROR -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-s157-%r@%h:%p -o ControlPersist=24h"  # one shared, authenticated connection: CREATE resets quick repeated logins
cr() { ssh $SHARE create "$@"; }
share() { ssh $SHARE -O check create 2> /dev/null || ssh $SHARE -fN create; }  # the master, detached, before any $(...)
share || true
PINNED="warm157.py warm.py reference/flags.txt code_audit.py batch_price.py stage90/adni_width.py"
PINNED+=" stage157/job_s157c.sh stage157/smoke.py stage157/smoke_read.py"  # one line: it goes into remote commands
BANK=""
for split in train val test; do
    BANK+=" ${split}_ids.npy"
    for key in t1 flair; do BANK+=" ${split}_$key.npy ${split}_${key}_res.npy"; done
done
hashes() { # HOST-FUNCTION DIR FILE...: "sha256  file" lines, sorted
    local fn=$1 dir=$2
    shift 2
    $fn "cd $dir && sha256sum $*" | sort -k2
}

check() {
    cr "true" || { echo "CREATE's ssh fails: authenticate at https://portal.arc.kcl.ac.uk/mfa/"; exit 1; }
    ra "true" || { echo "Run:ai's head node is not reachable"; exit 1; }
    cr "test ! -e $ROOT" || { echo "$ROOT already exists on CREATE"; exit 1; }
    for f in $PINNED; do ra "test -s $R/$f" || { echo "missing on Run:ai: $D/$f"; exit 1; }; done
    for f in $BANK; do ra "test -s $R/adni/bank_n4_192/$f" || { echo "missing on Run:ai: adni/bank_n4_192/$f"; exit 1; }; done
    local used quota need
    used=$(cr "getfattr --only-values -n ceph.dir.rbytes $SCRATCH")
    quota=$(cr "getfattr --only-values -n ceph.quota.max_bytes $SCRATCH")
    need=$(ra "cd $R/adni/bank_n4_192 && du -cb $BANK | tail -1 | cut -f1")
    echo "CREATE scratch: $((used / 10**9)) of $((quota / 10**9)) GB used; the bank needs $((need / 10**9)) GB"
    (( used + need + 20 * 10**9 < quota )) || { echo "not enough room on CREATE scratch (20 GB margin)"; exit 1; }
    echo "checks passed"
}

code() {
    local files
    files=$(ra "cd $REPO && find models training data utils eval out/regional_pilot_20261028/shim -name '*.py' | sort" \
        | tr '\n' ' ')  # one line: it goes into a remote command
    cr "mkdir -p $ROOT/$D/stage157 $ROOT/$D/stage90 $ROOT/$D/reference $ROOT/$D/adni/bank_n4_192"
    ra "cd $REPO && tar cf - $files" | cr "cd $ROOT && tar xf -"
    # shellcheck disable=SC2086
    ra "cd $R && tar cf - $PINNED" | cr "cd $ROOT/$D && tar xf -"
    local here there
    here=$( (hashes ra "$REPO" $files; hashes ra "$R" $PINNED) )
    there=$( (hashes cr "$ROOT" $files; hashes cr "$ROOT/$D" $PINNED) )
    [ "$here" = "$there" ] || { echo "the code on CREATE differs from Run:ai's"; diff <(echo "$here") <(echo "$there") | head; exit 1; }
    echo "code copied: $(wc -l <<< "$here") files, every sha256 equal"
    grep -E ' (warm157.py|warm.py|stage90/adni_width.py)$' <<< "$here" | cut -c1-12,65-
}

bank() {
    local dir=adni/bank_n4_192 f here there
    for f in $BANK; do
        if [ "$(cr "test -s $ROOT/$D/$dir/$f && echo yes || true")" = yes ]; then echo "$f already there"; continue; fi
        ra "cat $R/$dir/$f" | cr "cat > $ROOT/$D/$dir/$f.part && mv $ROOT/$D/$dir/$f.part $ROOT/$D/$dir/$f"
        echo "$(date '+%H:%M') streamed $f"
    done
    # shellcheck disable=SC2086
    here=$(hashes ra "$R/$dir" $BANK)
    # shellcheck disable=SC2086
    there=$(hashes cr "$ROOT/$D/$dir" $BANK)
    [ "$here" = "$there" ] || { echo "the bank on CREATE differs from Run:ai's"; diff <(echo "$here") <(echo "$there"); exit 1; }
    echo "$(date '+%H:%M') bank copied: 15 files, every sha256 equal"
    echo "$here" | cut -c1-12,65- > "$S/out/create_bank_sha256.txt"
}

case $PHASE in
    check) check ;;
    code) code ;;
    bank) bank ;;
    all)
        check
        [ "${DRY:-0}" = 1 ] && exit 0
        code
        bank
        echo "TRANSFER DONE"
        ;;
    *) echo "phase must be check, code, bank or all"; exit 1 ;;
esac
