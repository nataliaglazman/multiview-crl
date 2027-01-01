#!/bin/bash
# Stage 417 (rules: causal/stage417/RULES.md), the one GPU job: saved networks on people of SABRE, EPAD, PREVENT-AD and POPPY that no network saw. Nothing is trained.
# Files with one row a person stay in adni/stage417 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage417 H=$D/stage417 GIF=${S417_GIF:-/nfs/project/AMIGO}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person (ADNI or AMIGO)
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
CHECKS
mkdir -p "$O/logs" "$O/out" || stop "no folder"
tail -n 1 "$O/logs/new.log" 2> /dev/null | grep -q "CHECK COMPLETE" && { clean "$O/logs/new.log"; echo "$(date '+%F %T') JOB DONE new (already finished)"; exit 0; }
[ -d "$GIF" ] || stop "the GIF folder is not visible"
[ -w "$GIF" ] && echo "note: the GIF folder is not read-only here; the script only reads it"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
SHIM=out/regional_pilot_20261028/shim
echo "$(date '+%F %T') START stage 417 on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-64)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
export PYTHONPATH=$H:$D/stage228:$D/stage90:$D:$SHIM:.
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"core410": "stage417", "warm": "stage228"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
[ -s "$O/logs/new.log" ] && mv "$O/logs/new.log" "$O/logs/new_before_$(date +%s).log"
python "$H/new417.py" --bank "$A/bank_n4_96" --extra "$A/stage246/extra/bank" --keep "$A/stage276/extra_keep.npy" --gif "$GIF" --places "$A/stage410" \
    --plan "$H/plan417.json" --exports "$H/exports417.json" --out "$O/out" --rules "$H/RULES.md" ${S417_MORE:-} > "$O/logs/new.log" 2>&1
clean "$O/logs/new.log"
tail -n 1 "$O/logs/new.log" | grep -q "CHECK COMPLETE" || stop "new: $(tail -n 1 "$O/logs/new.log" | cut -c1-250)"
for f in "$O"/out/*.json "$O"/out/*.txt; do [ -e "$f" ] && clean "$f"; done
cat "$O/logs/new.log"
echo "$(date '+%F %T') JOB DONE new"
