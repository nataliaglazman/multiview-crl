#!/bin/bash
# With weight 0 this stage's trainer must train as stage 267's: the same 200 steps from the same seed with torch's deterministic algorithms, then the two models byte for byte. From the repo root.
D=out/burden_feasibility_20261102 S=$D/causal/stage370 PY=/home/ng24/miniconda3/envs/monai_env/bin/python T=$1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
run() { # name script extra
    PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:. $PY -c "import runpy, sys, torch; torch.use_deterministic_algorithms(True, warn_only=True); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" \
        "$2" $D/bank_causal_nofield_fixedpos_s370_cube "$T/$1" cold 200 200 --pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 31 --jitter 2 --rotate 3 --patch-weight 0 \
        --contrastive-loss-type infonce --predict-weight 0 --content-units 8 --seed 6 "${@:3}" > "$T/$1.log" 2>&1
}
run plain $D/causal/stage267/warm.py; run plain2 $D/causal/stage267/warm.py; run zero $S/warm370.py --place-weight 0; run one $S/warm370.py --place-weight 1
$PY - "$T" <<'P'
import sys, torch
m = {k: torch.load(f"{sys.argv[1]}/{k}/model.pt", map_location="cpu")["model"] for k in ("plain", "plain2", "zero", "one")}
for k in ("plain2", "zero", "one"):
    print(k, "against plain: largest difference", max(float((m[k][n] - v).abs().max()) for n, v in m["plain"].items()))
P
grep -h "^step " "$T"/{plain,zero,one}.log | grep global
