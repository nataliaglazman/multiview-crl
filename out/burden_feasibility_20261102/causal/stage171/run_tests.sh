#!/bin/bash
# Stage 171's tests on the PC (rules in causal/stage171/NOTES.md): its own (test_untied.py, test_score.py), then the
# trainer tests of stages 166 (test_parcel_warm.py) and 167 (test_parcel_batches.py), each run against stage 171's
# parcel_warm.py (stage171 first on the path), whose sha256 must be the one the notes record. Writes test.txt.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage171
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$S:$D/causal/stage166:$D/causal/stage167:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=4
{
    echo "== the trainer"
    echo "TRAINER $(sha256sum $S/parcel_warm.py | cut -c1-12)"
    echo "== stage 171's tests"
    $PY -m unittest discover -s $S -p 'test_*.py' 2>&1
    for name in test_parcel_warm test_parcel_batches; do
        echo "== $name against stage 171's parcel_warm.py"
        $PY - "$name" <<'PYEOF' 2>&1
import sys, unittest
import parcel_warm
assert "stage171" in parcel_warm.__file__, parcel_warm.__file__
print("parcel_warm from", parcel_warm.__file__)
suite = unittest.defaultTestLoader.loadTestsFromName(sys.argv[1])
raise SystemExit(0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1)
PYEOF
    done
} > $S/test.txt
cat $S/test.txt
