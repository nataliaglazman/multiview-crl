#!/bin/bash
# Stage 246 training submission (rules in causal/stage246/NOTES.md, written 17 Dec before any run). Only after the
# user's OK. Checks everything first, copies the trainer copy, export, job scripts and scoring code into the checkout's
# stage246/ (checksums checked), submits three V100 jobs (burden-s246-b-s{42,1,2}; the four A100 nodes and h1-h3 are
# excluded) and starts wait_s246.sh, which watches them and submits nothing. Scoring is its own step, after its own OK:
#   bash out/burden_feasibility_20261102/causal/stage246/wait_s246.sh score
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage246/submit_s246.sh      # checks only, prints what it would do
# Stage 233's submit_s233.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage246
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
EXCLUDE="$EXCLUDE --exclude-node h1 --exclude-node h2 --exclude-node h3"
RUN=adni_n4_96_codebatch_predict1_c20_50k_j3_amigo_s
CV=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s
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
    "$PY" -m unittest -q test_score246 test_extra246 > /dev/null 2>&1; then
    echo "the tests pass on the PC with stage246/'s copies"
else
    die "test_score246.py or test_extra246.py fails with stage246/ first and stage187/ (the cluster's arrangement)"
fi
copy=$(sha12 $S/warm.py)
grep -q "^copy $copy stage 233's copy efd1949e6324" $S/check_copy.txt && grep -q "^CHECK COPY PASSES" $S/check_copy.txt \
    || die "check_copy.txt does not pass for this copy ($copy)"
grep -q "^EXPORT PATH PASSES" $S/check_export.txt 2> /dev/null || die "check_export.txt does not pass"
[ "$(sha12 $S/batches.py 2> /dev/null)" = 101e156ede24 ] || die "batches.py is not stage 189's"
[ "$(sha12 $S/memorisation.py 2> /dev/null)" = ae0cecd5ed06 ] || die "memorisation.py is not stage 188's"
[ "$(sha12 $S/seed_stability.py 2> /dev/null)" = daf32adad324 ] || die "seed_stability.py is not stage 184's"
[ "$(sha12 $S/recon_check.py 2> /dev/null)" = f96c11f2fbc5 ] || die "recon_check.py is not stage 219's"
[ "$(sha12 $S/core240.py 2> /dev/null)" = "$(sha12 $D/causal/stage240/core240.py)" ] || die "core240.py is not stage 240's"
out=$(PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" -c "
import json, score246
m = json.load(open('$S/sim/margins.json'))
assert score246.MARGINS == m['margins'], 'score246.MARGINS is not sim/margins.json'
assert m['checks']['M']['passes'], 'check M of the simulation is under 80%: rule M is redesigned'
# correction 3 (17 Dec about 11:55): rule R is described only, so check R's rate is recorded, not required
print('the margins are sim/margins.json\'s; check M passes; check R', m['checks']['R']['rate'], 'described (rule R described only)')" 2>&1) \
    && echo "$out" || die "margins: $(tail -n 1 <<< "$out")"
# --- the cluster: gates P and E, the bank's pair against score246.GATE_E ---
gates=$(remote "cat $R/adni/stage246/extra/gates.json 2> /dev/null") || gates=""
out=$(PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. "$PY" -c "
import json, sys, score246
text = sys.stdin.read()
assert text.strip(), 'no gates.json on the cluster yet'
g = json.loads(text)
assert g['P']['pass'], 'gate P does not pass'
assert g['E']['pass'], 'gate E does not pass'
assert (g['E']['rows'], g['E']['sha256']) == (score246.GATE_E['rows'], score246.GATE_E['sha256']), 'GATE_E differs'
print(f\"gates P and E pass; the extra bank: {g['E']['rows']} rows, sha256 {g['E']['sha256'][:12]} (GATE_E)\")
" <<< "$gates" 2>&1) && echo "$out" || die "gates: $(tail -n 1 <<< "$out")"
# --- the cluster: code the jobs import, inputs, nothing of stage 246's training yet ---
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || die "adni_width.py changed"
remote "test ! -e $R/stage90/warm.py" || die "stage90/warm.py exists: the export would import it, not the copy"
remote "test -f $R/reference/flags.txt" || die "reference/flags.txt is missing: the trainer copy reads it"
same "$D/code_audit.py" "$R/code_audit.py"
same "$D/panel_check.py" "$R/stage90/panel_check.py"
same "$S/extra246.py" "$R/stage246/extra246.py"
for f in adni_anchors code_to_code own_parts shared_measures recross width retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
need="bank_n4_96/train_t1.npy bank_n4_96/train_ids.npy bank_n4_96/manifest.csv stage105/anchors.csv"
need="$need stage138/freesurfer.csv bank_n4_64/manifest.csv stage246/extra/gates.json stage246/extra/bank_counts.json"
need="$need stage246/extra/bank/manifest.csv stage246/extra/bank/train_t1.npy stage246/extra/bank/train_flair.npy"
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need stage233/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_half_s$s.npz"
    need="$need stage220/exports/$CV$s.npz logs/$CV$s.log runs/$CV$s/report.json runs/$CV$s/model.pt"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || die "missing on the cluster: $missing"
n_train=$(remote "awk -F, 'NR==1{for(i=1;i<=NF;i++)h[\$i]=i; next} \$h[\"split\"]==\"train\" && \$h[\"excluded\"]==0' \
    $R/adni/bank_n4_96/manifest.csv | wc -l")
[ "$n_train" = 1121 ] || die "bank_n4_96's manifest lists $n_train training subjects, not 1,121"
for s in 42 1 2; do
    remote "test ! -e $R/adni/runs/$RUN$s && test ! -e $R/adni/runs/${RUN}${s}_step20k && test ! -e $R/adni/logs/$RUN$s.log \
        && test ! -e $R/adni/stage246/DONE_B_s$s" || die "a stage 246 B run of seed $s exists"
done
remote "test ! -e $R/adni/stage246/exports && test ! -e $R/adni/stage246/exports_20k && test ! -e $R/adni/stage246/extra_codes \
    && test ! -e $R/adni/stage246/score.json" || die "adni/stage246 already holds exports, extra codes or a score"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || die "runai cannot list jobs: $jobs"
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then die "runai is not logged in"; fi
if grep -qE "burden-s246-(b-|score)" <<< "$jobs"; then die "a burden-s246 training or scoring job already exists"; fi
if [ "$FAILS" -gt 0 ]; then echo "DRY: $FAILS checks fail; nothing would be submitted"; exit 1; fi
echo "checks passed"
# --- copy, submit, watch ---
run remote "mkdir -p $R/stage246 $R/adni/logs"
for f in warm.py export246.py job_train246.sh job_s246_score.sh score246.py core246.py core240.py batches.py \
    memorisation.py seed_stability.py recon_check.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage246/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage246/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "the trainer copy, export, job scripts and scoring code copied"
submit() { # NAME SEED
    local cmd="cd $REPO && bash $D/stage246/job_train246.sh $2 >> $D/adni/logs/stage246_B_s$2.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for s in 42 1 2; do submit "burden-s246-b-s$s" "$s"; done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s246.sh" train > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the three training jobs; wait_s246.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
