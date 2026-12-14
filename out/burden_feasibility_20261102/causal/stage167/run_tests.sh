#!/bin/bash
# Stage 167's tests on the PC: its own (test_parcel_batches.py, test_score.py) and stage 166's 13 trainer tests run
# against stage 167's parcel_warm.py (stage167 first on the path). Writes test.txt.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage167
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$S:$D/causal/stage166:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4
{
    echo "== stage 167's tests"
    $PY -m unittest discover -s $S -p 'test_*.py' 2>&1
    echo "== stage 166's trainer tests against stage 167's parcel_warm.py"
    $PY - <<'PYEOF' 2>&1
import parcel_warm, unittest
assert "stage167" in parcel_warm.__file__, parcel_warm.__file__
print("parcel_warm from", parcel_warm.__file__)
suite = unittest.defaultTestLoader.loadTestsFromName("test_parcel_warm")
raise SystemExit(0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1)
PYEOF
} > $S/test.txt
cat $S/test.txt
