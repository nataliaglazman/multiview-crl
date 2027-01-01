#!/bin/bash
# Stage 392's check of the trainer's copy, on the made-up leftovers that mock392.sh left behind, with deterministic algorithms: (1) without --imix the copy trains exactly as stage 301's; (2) with --imix a
# run that is stopped and goes on ends exactly as an unbroken one; (3) at lam = 1 the mixed loss is the recipe's.   bash check_trainer392.sh WORK gPP
set -uo pipefail
W=$1 G=$2 PY=/home/ng24/miniconda3/envs/monai_env/bin/python; cd "$W/checkout" || exit 1
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage392 T=$W/trainer; rm -rf "${T:?}"; mkdir -p "$T/aside"; cp /home/ng24/projects/multiview-crl/$D/causal/stage392/det392.py "$H/"
echo 600 > /proc/self/oom_score_adj
export PATH=$(dirname $PY):$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
FLAGS="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 32 --code-batches 10 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 1"
REST=$D/stage90:$D:out/regional_pilot_20261028/shim:.
go() { # NAME TRAINER_FOLDER SHA EXTRA...
    local n=$1 p=$2 s=$3; shift 3
    TRAINER=$s PYTHONPATH=$p:$D/stage301:$REST python $H/det392.py train F16 $G $A/stage392/boxes $A/bank_n4_96 $A/bank_n4_192 "$T/$n/x_F16_${G}_x" cold 30 10 $FLAGS "$@"
}
go old $D/stage301 74919e5963e4 > "$T/old.log" 2>&1
go off $H/trainer 980164f79e62 > "$T/off.log" 2>&1
go one $H/trainer 980164f79e62 --imix > "$T/one.log" 2>&1
export TRAINER=980164f79e62
again() { PYTHONPATH=$H/trainer:$D/stage301:$REST PY=python bash $D/stage301/run_resumable.sh "$T/two.log" "$T/two/x_F16_${G}_x" "$T/aside" -- python $H/det392.py train F16 $G $A/stage392/boxes $A/bank_n4_96 $A/bank_n4_192 "$T/two/x_F16_${G}_x" cold 30 10 $FLAGS --imix --resume-every 7; }
mkdir -p "$T/two"
setsid bash -c "$(declare -f again); $(declare -p T A H D G FLAGS REST); again" > "$T/first.txt" 2>&1 & pid=$!
for i in $(seq 1800); do [ -e "$T/two/x_F16_${G}_x/model_00020.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; ls "$T/two/x_F16_${G}_x" | tr '\n' ' '; echo
again; grep -h "^resumed\|refused" "$T/two.log"
PYTHONPATH=$H/trainer:$D/stage301:$REST python - "$T" "x_F16_${G}_x" <<'END'
import sys, numpy as np, torch, warm
t, n = sys.argv[1:]
state = lambda r, f="model.pt": torch.load(f"{t}/{r}/{n}/{f}", map_location="cpu", weights_only=False)
def same(a, b):
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return torch.equal(a, b) if torch.is_tensor(a) else a == b
files = ("model_00010.pt", "model_00020.pt", "model.pt")
pair = lambda a, b: all(same(state(a, f)[k], state(b, f)[k]) for f in files for k in ("model", "pool", "step"))
print("(1) without --imix as stage 301's trainer:", pair("old", "off"))
print("(2) stopped and continued as unbroken, with --imix:", pair("one", "two"), "| --imix changes the training:", not pair("off", "one"))
import training.losses as losses
sys.argv = ["x"]; args = warm.run_args(); sim, crit, r, far = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss(), np.random.default_rng(3), 0
for _ in range(5):
    pair = torch.from_numpy(r.standard_normal((2, 32, 32))); pair[1] += pair[0]
    recipe = losses.infonce_loss(warm.T.standardize_contrastive_code(pair), sim_metric=sim, criterion=crit, tau=args.tau, estimated_content_indices=[list(range(32))], subsets=[(0, 1)], cross_view_negs_only=True)
    for v in (0, 1):
        far = max(far, abs(float(warm.imix_infonce(pair[v], pair[1 - v], r.permutation(32), 1.0, args.tau, sim) - recipe)))
print(f"(3) at lam = 1 the recipe's loss within {far:.1e} of", round(float(recipe), 3))
END
