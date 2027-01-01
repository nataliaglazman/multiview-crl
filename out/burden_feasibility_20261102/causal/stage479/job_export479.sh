#!/bin/bash
# Stage 479 (rules: RULES.md), the GPU job: codes of 15 saved networks for stage 425's people. Nothing is trained.   bash out/burden_feasibility_20261102/stage479/job_export479.sh
# Files with one row a person stay in adni/stage479 on the cluster. Always exits 0; the last line says how it ended. A pod that is started again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage479 H=$D/stage479
say() { echo "$(date '+%F %T') $*"; }
stop() { say "JOB FAILED: $*"; exit 0; }
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
mkdir -p "$O/logs" || stop "no folder"
[ -e "$O/DONE_export" ] && { say "JOB DONE export (done before this start)"; exit 0; }
(cd "$H" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd "$A" && sha256sum -c --quiet "$OLDPWD/$H/inputs479.sha256") || stop "an input changed"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
say "START stage 479 export on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$H:$D/stage384:$D/stage420:$D:out/regional_pilot_20261028/shim:.
python - <<'END' || stop "a module comes from another place"
import hashlib, importlib
for m, (d, sha) in {"export479": ("stage479", ""), "export463": ("stage479", "97552c42a3df"), "netlist": ("stage479", ""), "styleout418": ("stage479", "7f14dc755e76"), "style420": ("stage479", "d836fdfe36e7"), "export384": ("stage384", "45f8d9f841ec"), "warm": ("stage420", "554f7c5bbcae")}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d and hashlib.sha256(open(f, "rb").read()).hexdigest().startswith(sha), (m, f)
END
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || [ -n "${S479_TRIAL:-}" ] || stop "no GPU"
python "$H/export479.py" --adni "$A" --out "$O" --limit 3600 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/export.log
touch "$O/DONE_export"; say "JOB DONE export"
