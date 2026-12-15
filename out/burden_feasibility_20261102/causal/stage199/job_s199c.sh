#!/bin/bash
#SBATCH --job-name=s199c
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h200|l40s
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/users/k24058220/crl199/out/burden_feasibility_20261102/logs/stage199c.log
# Stage 199, run 3 (amendment A2: the dense readout), one Slurm GPU job on CREATE (rules in causal/stage199/NOTES.md):
# stage 131's 2 mm backbone (T1 view) with DenseReadout3d in place of TailCode, a 20-unit code, a linear map to
# FreeSurfer's MTL, DGM and VENT own parts, five folds over stage 156's subjects, then the rules. The working copy is
# /scratch/users/k24058220/crl199, laid out as the Run:ai repository (code and inputs copied from there). Per-subject
# predictions stay in adni/stage199c/. Only score.json and rules.txt are meant to leave CREATE; each is checked for a
# subject ID first. The job always exits 0; its last line says DONE or FAILED.
set -uo pipefail
REPO=/scratch/users/k24058220/crl199
cd "$REPO" || { echo "no $REPO"; exit 0; }
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage199c
PYTHON=$HOME/.conda/envs/multiview-env/bin/python
fail() { echo "$(date '+%F %T') stage 199 run 3 FAILED: $1"; exit 0; }
mkdir -p "$O" || fail "cannot make $O"
export PYTHONPATH=$D/stage199c:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "$(date '+%F %T') stage 199 run 3 on $(hostname), Slurm job ${SLURM_JOB_ID:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for f in $D/warm.py $D/reference/flags.txt training/main_conv_synthetic.py models/multiview_encoder.py models/dense_readout.py; do
    echo "  $(sha256sum "$f" | cut -c1-12) $f"
done
[ -e "$O/score.json" ] && fail "adni/stage199c/score.json already exists"
"$PYTHON" -c "import warm, region_adni as R, score179, supervise199, hashlib, torch
assert warm.__file__.endswith('burden_feasibility_20261102/warm.py'), warm.__file__
assert hashlib.sha256(open(warm.__file__, 'rb').read()).hexdigest()[:12] == '69506dc92387', 'warm.py changed'
assert R.__file__.endswith('/stage156/region_adni.py') and score179.__file__.endswith('/stage179/score179.py')
assert supervise199.__file__.endswith('/stage199c/supervise199.py')
assert torch.cuda.is_available(), 'no GPU'
print('modules: the Run:ai warm.py (69506dc92387); stage156, stage179 and stage199c as expected; torch', torch.__version__)" \
    || fail "modules"
"$PYTHON" "$D/stage199c/supervise199.py" "$O/score.json" --work "$A/stage156/work" --bank "$A/bank_n4_96" \
    --cached156 "$D/stage199c/stage156_score.json" --preds "$O/predictions.npz" \
    --exports156 "$A/stage131/exports" --ae96 "$A/stage144/ae96/trained.npz" \
    --ae96-untrained "$A/stage144/ae96/untrained.npz" --floors "$A/stage156/floors" --stage150 "$A/stage150" \
    --manifest "$A/bank_n4_96/manifest.csv" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --jobs 8 --readout dense
status=$?
[ -s "$O/score.json" ] || fail "supervise199.py exited with status $status and wrote no score.json"
"$PYTHON" "$D/stage199c/supervise199.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 199 run 3 stops on a check (see rules.txt)"
echo "$(date '+%F %T') stage 199 run 3 DONE"
exit 0
