# sourced: paths, from the repository root
cd /home/ng24/projects/multiview-crl || exit 1
D=$PWD/out/burden_feasibility_20261102 S=$D/causal/stage407 PY=/home/ng24/miniconda3/envs/monai_env/bin/python BANK=$D/bank_causal_nofield_fixedpos
export PYTHONPATH=$D:$PWD/out/regional_pilot_20261028/shim:$PWD PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
