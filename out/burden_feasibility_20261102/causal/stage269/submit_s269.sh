#!/bin/bash
# Run on the research PC. DRY=1 tests and checks inputs only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage269
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s269
PY=$HOME/miniconda3/envs/monai_env/bin/python
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
export PYTHONPATH=$S:$D/causal/stage268:$D/causal/stage251:$D/causal/stage240:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -m unittest -q test_score269 test_score268 test_core240
(
    cd "$D"
    sha256sum causal/stage240/{core240,memorisation}.py causal/stage251/score251.py causal/stage268/score268.py \
        causal/stage187/{adni_anchors,width,code_to_code,recross,own_parts,shared_measures}.py panel_check.py residual.py |
        sed -e 's|  causal/|  |' -e 's|  panel_check.py|  stage90/panel_check.py|'
) | remote "cd $R && sha256sum -c -"
remote "cd $R && test ! -e adni/stage269 && test ! -e adni/logs/stage269.log && test ! -e stage269"
remote "cd $R/adni && bash -se" <<'CHECK'
for file in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv bank_n4_96/{basis_t1,basis_flair}.npz \
    bank_n4_96/{train,val,test}_{t1,flair,ids}.npy; do test -s "$file"; done
for seed in 42 1 2; do
    run=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$seed
    test -s "stage251/exports/$run.npz"
    test -s "stage251/exports_10k/${run}_step10k.npz"
done
CHECK
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1")
grep -q 'Workload' <<< "$jobs" || { echo 'Could not verify Run:ai session'; exit 1; }
if grep -qw "$JOB" <<< "$jobs"; then echo "$JOB already exists"; exit 1; fi
echo "Checks passed for $JOB"
if [ "${DRY:-0}" = 1 ]; then exit 0; fi
remote "mkdir $R/stage269"
scp -q -o BatchMode=yes "$S/score269.py" "$S/kernel269.py" "$S/job_s269.sh" "aicheadnode:$R/stage269/"
(cd "$S" && sha256sum score269.py kernel269.py job_s269.sh) | remote "cd $R/stage269 && sha256sum -c -"
cmd="cd $REPO && bash $D/stage269/job_s269.sh > $D/adni/logs/stage269.log 2>&1"
remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
