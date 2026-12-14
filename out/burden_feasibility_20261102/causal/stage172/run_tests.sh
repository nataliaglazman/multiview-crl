#!/bin/bash
# Stage 172's tests on the PC (rules in HANDOFF section 6, written 10 Dec 05:51): its own (test_score.py), then the
# trainer tests of stages 166 (13), 167 (test_parcel_batches.py) and 169 (test_dense.py), each run against stage 172's
# parcel_warm.py (stage172 first on the path), which must be byte-identical to stage 169's. Writes test.txt.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage172
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$S:$D/causal/stage166:$D/causal/stage167:$D/causal/stage169:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=4
{
    echo "== the trainer: stage 172's copy against stage 169's"
    if cmp -s $S/parcel_warm.py $D/causal/stage169/parcel_warm.py; then
        echo "IDENTICAL $(sha256sum $S/parcel_warm.py | cut -c1-12)"
    else
        echo "DIFFERS"
    fi
    echo "== stage 172's tests"
    $PY -m unittest discover -s $S -p 'test_*.py' 2>&1
    for name in test_parcel_warm test_parcel_batches test_dense; do
        echo "== $name against stage 172's parcel_warm.py"
        $PY - "$name" <<'PYEOF' 2>&1
import sys, unittest
import parcel_warm
assert "stage172" in parcel_warm.__file__, parcel_warm.__file__
print("parcel_warm from", parcel_warm.__file__)
suite = unittest.defaultTestLoader.loadTestsFromName(sys.argv[1])
raise SystemExit(0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1)
PYEOF
    done
} > $S/test.txt
cat $S/test.txt
