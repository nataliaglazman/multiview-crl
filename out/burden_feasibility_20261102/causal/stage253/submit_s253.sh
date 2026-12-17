#!/bin/bash
# Stage 253 submission (rules in causal/stage253/NOTES.md, written 17 Dec before any run). Only after the user's OK,
# which covers the three training jobs and the scoring job the watcher submits when they end (NOTES.md, "Runs as").
# Checks everything first, copies the trainer copy, export, job scripts and scoring code into the checkout's stage253/
# (checksums checked), submits three V100 jobs (burden-s253-g-s{42,1,2}; the four A100 nodes and h1-h3 are excluded)
# and starts wait_s253.sh, which watches them, submits the CPU scoring job (burden-s253-score) when they end, and copies
# back the aggregates.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage253/submit_s253.sh      # checks only, prints what it would do
# Stage 246's submit_s246.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage253
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
EXCLUDE="$EXCLUDE --exclude-node h1 --exclude-node h2 --exclude-node h3"
RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_regauge_s
CV=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s
C=adni_n4_96_codebatch_predict1_c20_20k_j3_s
FAILS=0
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
# A failed check stops a real submission at once; a DRY run reports every failed check and then stops.
die() { echo "CHECK FAILS: $*"; if [ "${DRY:-0}" = 1 ]; then FAILS=$((FAILS + 1)); else exit 1; fi; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2 2> /dev/null" | cut -c1-64)
    [ "$here" = "$there" ] || die "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"
}
sha12() { sha256sum "$1" | cut -c1-12; }
# --- the PC: tests, checks, the module copies, the margins ---
if PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_score253 > /dev/null 2>&1; then
    echo "the tests pass on the PC with stage253/'s copies"
else
    die "test_score253.py fails with stage253/ first and stage187/ (the cluster's arrangement)"
fi
copy=$(sha12 $S/warm.py)
grep -q "^copy $copy stage 220's copy f7e9b6412679" $S/check_copy.txt 2> /dev/null \
    && grep -q "^CHECK COPY PASSES" $S/check_copy.txt || die "check_copy.txt does not pass for this copy ($copy)"
grep -q "^EXPORT PATH PASSES" $S/check_export.txt 2> /dev/null || die "check_export.txt does not pass"
[ "$(sha12 $S/batches.py 2> /dev/null)" = 101e156ede24 ] || die "batches.py is not stage 189's"
[ "$(sha12 $S/memorisation.py 2> /dev/null)" = ae0cecd5ed06 ] || die "memorisation.py is not stage 188's"
[ "$(sha12 $S/seed_stability.py 2> /dev/null)" = daf32adad324 ] || die "seed_stability.py is not stage 184's"
[ "$(sha12 $S/recon_check.py 2> /dev/null)" = f96c11f2fbc5 ] || die "recon_check.py is not stage 219's"
[ "$(sha12 $S/core240.py 2> /dev/null)" = "$(sha12 $D/causal/stage240/core240.py)" ] || die "core240.py is not stage 240's"
[ "$(sha12 $S/core246.py 2> /dev/null)" = "$(sha12 $D/causal/stage246/core246.py)" ] || die "core246.py is not stage 246's"
out=$(PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" -c "
import json, score253
m = json.load(open('$D/causal/stage246/sim/margins.json'))
assert score253.MARGINS == m['margins'], 'score253.MARGINS is not stage 246\'s sim/margins.json'
# check M is the one a rule of this stage rests on; check R fails for stage 246's rule R, which this stage does not use
# (D_R is described, NOTES.md)
assert m['checks']['M']['passes'], 'stage 246\'s check M is under 80%'
print('the margins are stage 246\'s sim/margins.json\'s; its check M passes (rule R, not used here, is stage 246\'s)')
" 2>&1) && echo "$out" \
    || die "margins: $(tail -n 1 <<< "$out")"
# --- the cluster: code the jobs import, inputs, nothing of stage 253's yet ---
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || die "adni_width.py changed"
remote "test ! -e $R/stage90/warm.py" || die "stage90/warm.py exists: the export would import it, not the copy"
remote "test -f $R/reference/flags.txt" || die "reference/flags.txt is missing: the trainer copy reads it"
same "$D/code_audit.py" "$R/code_audit.py"
same "$D/panel_check.py" "$R/stage90/panel_check.py"
for f in adni_anchors code_to_code own_parts shared_measures recross width retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
need="bank_n4_96/train_t1.npy bank_n4_96/train_ids.npy bank_n4_96/val_ids.npy bank_n4_96/test_ids.npy"
need="$need bank_n4_96/manifest.csv stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage131/exports/$C$s.npz stage220/exports/$CV$s.npz logs/$CV$s.log runs/$CV$s/report.json"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || die "missing on the cluster: $missing"
n_train=$(remote "awk -F, 'NR==1{for(i=1;i<=NF;i++)h[\$i]=i; next} \$h[\"split\"]==\"train\" && \$h[\"excluded\"]==0' \
    $R/adni/bank_n4_96/manifest.csv | wc -l")
[ "$n_train" = 1121 ] || die "bank_n4_96's manifest lists $n_train training subjects, not 1,121"
for s in 42 1 2; do
    remote "test ! -e $R/adni/runs/$RUN$s && test ! -e $R/adni/logs/$RUN$s.log && test ! -e $R/adni/stage253/DONE_G_s$s" \
        || die "a stage 253 G run of seed $s exists"
done
remote "test ! -e $R/adni/stage253/exports && test ! -e $R/adni/stage253/score.json" \
    || die "adni/stage253 already holds exports or a score"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || die "runai cannot list jobs: $jobs"
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then die "runai is not logged in"; fi
if grep -qE "burden-s253-(g-|score)" <<< "$jobs"; then die "a burden-s253 training or scoring job already exists"; fi
if [ "$FAILS" -gt 0 ]; then echo "DRY: $FAILS checks fail; nothing would be submitted"; exit 1; fi
echo "checks passed"
# --- copy, submit, watch ---
run remote "mkdir -p $R/stage253 $R/adni/logs"
for f in warm.py export253.py job_train253.sh job_s253_score.sh score253.py core246.py core240.py batches.py \
    memorisation.py seed_stability.py recon_check.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage253/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage253/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the trainer copy, export, job scripts and scoring code copied"
submit() { # NAME SEED
    local cmd="cd $REPO && bash $D/stage253/job_train253.sh $2 >> $D/adni/logs/stage253_G_s$2.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for s in 42 1 2; do submit "burden-s253-g-s$s" "$s"; done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s253.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the three training jobs; wait_s253.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
