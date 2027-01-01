#!/bin/bash
# Stage 410 (rules: causal/stage410/RULES.md), the one GPU job: stretch a structure in scans no network saw, watch the code. Nothing is trained.
# Files with one row a person (base.npz, moved_NN.npz) stay in adni/stage410 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it
# ended. A pod that is started again keeps the pieces that are whole.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage410 H=$D/stage410 SEGS=${S410_SEGS:-/nfs/home/nglazman/data/ADNI_synthseg_segs_mni}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
CHECKS
mkdir -p "$O/logs" "$O/starts" || stop "no folder"
grep -q "CHECK COMPLETE" "$O/logs/check.log" 2> /dev/null && { echo "$(date '+%F %T') JOB DONE check (already finished)"; exit 0; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
SHIM=out/regional_pilot_20261028/shim
echo "$(date '+%F %T') START stage 410 on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-64)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
for s in 42 1 2; do  # the runs' true starts; contrastive and autoencoder of one seed share one
    run=$A/runs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$s
    [ -s "$O/starts/s$s/model.pt" ] && [ -s "$O/starts/s$s/report.json" ] && continue
    mkdir -p "$O/starts/s$s"
    PYTHONPATH=$D/stage353:$D/stage90:$D:$SHIM:. python "$D/stage355/pilot355.py" start "$run" "$O/starts/s$s/model.new" > "$O/logs/start_s$s.log" 2>&1 || stop "start $s: $(tail -n 1 "$O/logs/start_s$s.log" | cut -c1-200)"
    cp "$run/report.json" "$O/starts/s$s/" && mv "$O/starts/s$s/model.new" "$O/starts/s$s/model.pt" || stop "start $s not saved"
done
python - "$O" <<'END' || stop "the saved pieces could not be looked at"
import sys, zipfile
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob("*.npz")):  # a pod stopped while writing leaves half a file
    try:
        whole = zipfile.ZipFile(f).testzip() is None
    except zipfile.BadZipFile:
        whole = False
    if not whole:
        f.unlink()
        print("half a piece removed:", f.name)
END
export PYTHONPATH=$H:$D/stage228:$D/stage90:$D:$SHIM:.
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"core410": "stage410", "warm": "stage228"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
[ -s "$O/logs/check.log" ] && mv "$O/logs/check.log" "$O/logs/check_before_$(date +%s).log"
python "$H/adni410.py" --bank "$A/bank_n4_96" --segs "$SEGS" --people "$A/stage384/local/people.npz" --measures "$H/measures371.json" --anchors "$A/stage105/anchors.csv" \
    --freesurfer "$A/stage138/freesurfer.csv" --plan "$H/plan410.json" --exports "$H/exports410.json" --out "$O" --rules "$H/RULES.md" ${S410_MORE:-} > "$O/logs/check.log" 2>&1
clean "$O/logs/check.log"
tail -n 1 "$O/logs/check.log" | grep -q "CHECK COMPLETE" || stop "check: $(tail -n 1 "$O/logs/check.log" | cut -c1-250)"
clean "$O/forecast.json" "$O/result.json" "$O/rule.txt"
echo "$(date '+%F %T') JOB DONE check"
