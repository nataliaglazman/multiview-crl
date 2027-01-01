#!/bin/bash
# Stage 316: tests job316.sh on the PC's GPU with runs of 120 steps, in a stand-in tree laid out like the cluster checkout
# (T/repo/out/burden_feasibility_20261102/...). The bank is the main bank by links, with a made-up manifest. The E command is not
# deterministic on this GPU (stage 301), so the exactness of a resume is not tested again here (stage 301's gates did).
#   bash test_job316.sh T      (T: an empty scratch folder; it is replaced)
# A: a run from start to end: done mark, codes at steps 40, 80 and 120, equal to stage 277's bundler on the finished run.
# B: started again: left alone.   C: killed after step 50, started again: carries on from step 40 and ends in DONE.
# D: a trainer that always fails: exit 1 twice, then FAILED and exit 0; a fourth start does nothing.
# F: another GPU: refused with a FAILED mark and exit 0.
set -uo pipefail
T=${1:?name a scratch folder}
S=$(cd "$(dirname "$0")" && pwd)
DR=$(cd "$S/../.." && pwd)
REPO=$(cd "$DR/../.." && pwd)
TD=$T/repo/out/burden_feasibility_20261102
rm -rf "$T"
mkdir -p "$TD"/{logs,runs,stage316/banks,stage267,stage277} "$T/bin"
for d in data eval models training utils; do ln -s "$REPO/$d" "$T/repo/$d"; done
ln -s "$REPO/out/regional_pilot_20261028" "$T/repo/out/regional_pilot_20261028"
for f in "$DR"/*.py; do ln -s "$f" "$TD/"; done
ln -s "$DR/reference" "$TD/reference"
mkdir "$TD/stage301"; cp "$DR"/causal/stage301/{warm.py,run_resumable.sh,resume301.py} "$TD/stage301/"
for f in "$DR"/causal/stage267/*.py; do cp "$f" "$TD/stage267/"; done
cp "$DR/causal/stage277/bundle277.py" "$TD/stage277/"
cp "$S/job316.sh" "$S/codes316.py" "$TD/stage316/"
for p in g01 g05 g10 g11; do
    b=$TD/bank_causal_nofield_fixedpos_$p
    mkdir "$b"; for f in "$DR"/bank_causal_nofield_fixedpos/*.np[yz]; do ln -s "$f" "$b/"; done
    echo '{"test": true}' > "$b/manifest.json"; cp "$b/manifest.json" "$TD/stage316/banks/manifest_$p.json"
done
export PY=$HOME/miniconda3/envs/monai_env/bin/python S316_STEPS=120 S316_EVERY=40 S316_SAVE=20 S316_READ="40 80 120"
export S316_GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)" PYTHONWARNINGS=ignore
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
J="$TD/stage316/job316.sh"
ok() { if [ "$1" = 1 ]; then echo "  ok: $2"; else echo "  FAIL: $2"; BAD=1; fi; }
BAD=0
echo "A $(date +%T)"; bash $J g01 166 > $T/a.out 2>&1; st=$?
ok $([ $st = 0 ] && [ -e $TD/stage316/DONE_g01_s166 ] && echo 1) "exit 0 and a done mark"
ok $([ "$(ls $TD/runs/${P}_g01_codebatch_predict0_c8_80k_s166 | grep -c 'model_00')" = 3 ] && echo 1) "three checkpoints kept, resume.pt gone: $(ls $TD/runs/${P}_g01_codebatch_predict0_c8_80k_s166 | tr '\n' ' ')"
(cd $T/repo && PYTHONPATH=$TD/stage267:$TD:out/regional_pilot_20261028/shim:. $PY $TD/stage277/bundle277.py \
    out/burden_feasibility_20261102/runs/${P}_g01_codebatch_predict0_c8_80k_s166 $T/b.npz > $T/b.out 2>&1)
$PY - $TD/stage316/codes/g01_s166.npz $T/b.npz <<'EOF'; ok $([ $? = 0 ] && echo 1) "codes at 120 equal stage 277's bundler's; steps differ from each other"
import sys, numpy as np
c, b = np.load(sys.argv[1]), np.load(sys.argv[2], allow_pickle=True)
print("  ", {k: c[k].shape for k in c.files if k != "meta"})
assert np.array_equal(c["test_120"][0], b["emb_view1"]) and np.array_equal(c["test_120"][1], b["emb_view2"])
assert not np.allclose(c["test_40"], c["test_120"]) and not np.allclose(c["train_120"], c["test_120"])
EOF
echo "B $(date +%T)"; bash $J g01 166 > $T/b2.out 2>&1; ok $([ $? = 0 ] && grep -q "already done" $T/b2.out && echo 1) "a finished run is left alone"
echo "C $(date +%T)"; L=$TD/logs/${P}_g05_codebatch_predict0_c8_80k_s167.log
setsid bash $J g05 167 > $T/c1.out 2>&1 & pid=$!
for i in $(seq 600); do grep -qa '^step *50 global' $L 2> /dev/null && break; sleep .2; done
kill -9 -- -$pid; wait $pid 2> /dev/null; sleep 1
ok $([ ! -e $TD/stage316/DONE_g05_s167 ] && [ -e $TD/runs/${P}_g05_codebatch_predict0_c8_80k_s167/resume.pt ] && echo 1) "killed after step 50, a save is there"
bash $J g05 167 > $T/c2.out 2>&1; st=$?
ok $([ $st = 0 ] && [ -e $TD/stage316/DONE_g05_s167 ] && [ "$(grep -ca '^resumed at step' $L)" = 1 ] && echo 1) "carried on: $(grep -a '^resumed at step' $L | cut -c1-60)"
ok $([ ! -e $TD/stage316/logs/errors_g05_s167.txt ] && [ -z "$(ls $TD/stage316/aside)" ] && echo 1) "nothing counted as an error, nothing moved aside"
echo "D $(date +%T)"; mv $TD/stage301/warm.py $T/warm.keep; cp $T/warm.keep $TD/stage301/warm.py
sed -i 's/ --jitter 2 --rotate 3 / --jitter 2 --rotate 3 --no-such-option /' $J
for k in 1 2 3 4; do bash $J g10 168 > $T/d$k.out 2>&1; echo $? >> $T/d.status; done
ok $([ "$(tr '\n' ' ' < $T/d.status)" = "1 1 0 0 " ] && [ -e $TD/stage316/FAILED_g10_s168 ] && echo 1) "three errors, then it stops: exit codes $(tr '\n' ' ' < $T/d.status)"
ok $(grep -q "failed three times" $T/d4.out && echo 1) "a fourth start does nothing"
echo "F $(date +%T)"; S316_GPU="Tesla V100-SXM2-32GB" bash $J g11 166 > $T/f.out 2>&1
ok $([ $? = 0 ] && grep -q "REFUSED: the GPU is" $T/f.out && [ -e $TD/stage316/FAILED_g11_s166 ] && echo 1) "another GPU is refused"
[ $BAD = 0 ] && echo "ALL PASS $(date +%T)" || echo "SOMETHING FAILED $(date +%T)"
