#!/bin/bash
# Best 8-unit code (stage 64's c8_e500_s3): the analyses stage 64 did not run. No training.
set -e
cd /home/ng24/projects/multiview-crl
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
PY=~/miniconda3/envs/monai_env/bin/python
for learner in linear rbf; do
  s=""; [ $learner = rbf ] && s=_rbf
  nice -n 10 $PY -m eval.causal.tabular_benchmark --view each --effects-only --learner $learner --counterfactual \
    --counterfactual-modifiers score own --bundles c8=out/burden_feasibility_20261102/causal/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_s3.npz --floors c8=out/burden_feasibility_20261102/causal/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_s3.floor.npz \
    --out out/burden_feasibility_20261102/causal/supervisor_20261125/counterfactual_c8$s.json > out/burden_feasibility_20261102/causal/supervisor_20261125/counterfactual_c8$s.log 2>&1
  echo "$(date +%H:%M) counterfactual $learner done"
done
nice -n 10 $PY out/burden_feasibility_20261102/block_tabular.py out/burden_feasibility_20261102/causal/supervisor_20261125/block_tabular_c8.json out/burden_feasibility_20261102/causal/stage52 c8=out/burden_feasibility_20261102/causal/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_s3.npz 2>&1 | grep -v Warning > out/burden_feasibility_20261102/causal/supervisor_20261125/block_tabular_c8.log
echo "$(date +%H:%M) block_tabular done"
nice -n 10 $PY out/burden_feasibility_20261102/factoriser.py out/burden_feasibility_20261102/causal/supervisor_20261125/measured_default_c8.json out/burden_feasibility_20261102/runs/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_s3 --anchor-source measured \
  --anchors brain ventricle thickness temporal > out/burden_feasibility_20261102/causal/supervisor_20261125/measured_default_c8.txt 2>&1
echo "$(date +%H:%M) factoriser done"
