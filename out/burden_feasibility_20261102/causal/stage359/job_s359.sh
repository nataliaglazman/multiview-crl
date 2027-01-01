#!/bin/bash
# Stage 359 (rules: causal/stage359/NOTES.md): TwoNN on the 1 mm codes that stage 328 read, against stage 357's 2 mm readings. One CPU job, nothing trained.
# Writes adni/stage359/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod
# again; the last line says how it ended.
#   bash out/burden_feasibility_20261102/stage359/job_s359.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage359
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') FINE TEST FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
check $D/stage359/score359.py e430a341776d
check $D/stage357/score357.py d6d47775efcb
check $D/stage357/codes357.json 4221da8c077b
check $D/stage347/codes347.json 53c7ed960ccb
check $D/stage328/codes328.json 1707afa15d5f
check $D/stage262/score262.py 8a2af2876a8e
check $D/stage262/dupcheck262.py 82c12bc70f58
check $D/stage244/score244.py c43d44b30473
check $D/stage107/adni_purepy.py ce1c901f4d23
check $A/stage357/twonn.json e2d167d8106b
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/bank_n4_64/manifest.csv 23f7a76184c5
export PYTHONPATH=$D/stage359:$D/stage357:$D/stage262:$D/stage244:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') stage 359 fine test on $(hostname)"
python - <<'END' || stop "a module comes from another place"
import importlib

want = {"score359": "stage359", "score357": "stage357", "score262": "stage262", "dupcheck262": "stage262", "score244": "stage244", "adni_purepy": "stage107"}
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
END
python "$D/stage359/score359.py" files --adni "$A" || stop "a code file is not the named one"
mkdir -p "$O/logs"
python "$D/stage359/score359.py" read "$T/twonn.json" --adni "$A" > "$O/logs/twonn.log" 2>&1 || stop "$(tail -n 1 "$O/logs/twonn.log" | cut -c1-200)"
n=$(cat "$T/twonn.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
cp "$T/twonn.json" "$O/twonn.json" || stop "copy"
python "$D/stage359/score359.py" rule "$O/twonn.json" --out "$O/rule.txt" || stop "rule"
echo "$(date '+%F %T') FINE TEST DONE"
