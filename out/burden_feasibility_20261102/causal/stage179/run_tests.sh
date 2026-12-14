#!/bin/bash
# Stage 179's tests on the PC (rules in causal/stage179/NOTES.md): its trainer is stage 172's parcel_warm.py with one
# guard removed (the refusal of --parcel-batches with --real); the diff must be exactly those two lines. Then the
# trainer tests of stages 166 (test_parcel_warm), 167 (test_parcel_batches) and 169 (test_dense), each run against
# stage 179's copy (stage179 first on the path). Writes test.txt.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage179
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$S:$D/causal/stage166:$D/causal/stage167:$D/causal/stage169:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=4
{
    echo "== the trainer: stage 179's copy against stage 172's"
    if [ "$(diff $D/causal/stage172/parcel_warm.py $S/parcel_warm.py | grep -c '^<')" = 2 ] \
        && [ "$(diff $D/causal/stage172/parcel_warm.py $S/parcel_warm.py | grep -c '^>')" = 0 ] \
        && diff $D/causal/stage172/parcel_warm.py $S/parcel_warm.py | grep -q 'parcel-batches is for the synthetic bank'; then
        echo "ONE GUARD REMOVED $(sha256sum $S/parcel_warm.py | cut -c1-12)"
    else
        echo "DIFFERS MORE"
    fi
    for name in test_parcel_warm test_parcel_batches test_dense; do
        echo "== $name against stage 179's parcel_warm.py"
        $PY - "$name" <<'PYEOF' 2>&1
import sys, unittest
import parcel_warm
assert "stage179" in parcel_warm.__file__, parcel_warm.__file__
print("parcel_warm from", parcel_warm.__file__)
suite = unittest.defaultTestLoader.loadTestsFromName(sys.argv[1])
raise SystemExit(0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1)
PYEOF
    done
} > $S/test.txt
cat $S/test.txt
