#!/bin/bash
# Stage 472 (rules: causal/stage472/RULES.md), the GPU job: the codes of 32 saved autoencoder parcels for stage 425's people. Nothing is trained; from stage 425's job_export425.sh.
# Files with one row a person stay in adni/stage472 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage472 H=$D/stage472
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
check $D/stage400/export400.py 046193e35a76
check $D/stage384/export384.py 45f8d9f841ec
check $D/stage313/warm.py dce3bcec9fd4
check $D/stage367/one367.py d7e7f2c1be26
check $D/stage330/window330.py 4ae52d88c660
check $D/stage330/maps330.npz 2b634e72aabc
check $A/bank_n4_192/bank_meta.json 77a269463387
check $D/stage406/export406.py 33e2d72541cd
check $A/stage330/joined.json 391e869f51c5
check $A/stage276/extra_keep.npy c1a0ce69af89
check $A/stage276/extra192/train_ids.npy ee2fb22cacd8
check $A/bank_n4_192/test_ids.npy 110f6930ec07
check $D/stage425/export425.py d8bedb28c9d1
(cd "$H" && sha256sum -c --quiet files.sha256) > /dev/null 2>&1 || stop "a file of stage 472 is not the tested one"
(cd "$A" && sha256sum -c --quiet "$OLDPWD/$H/export_inputs.sha256") > /dev/null 2>&1 || stop "a saved code is not the checked one"
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
echo "$(date '+%F %T') START stage 472 export on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-64)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$H:$D/stage425:$D/stage406:$D/stage400:$D/stage384:$D/stage313:$D/stage367:$D/stage330:$D/stage256:$D/stage252:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"export472": "stage472", "export425": "stage425", "export406": "stage406", "one367": "stage367", "export400": "stage400", "export384": "stage384", "warm": "stage313", "window330": "stage330"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
python "$H/export472.py" --adni "$A" --out "$O" --limit 3600 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE export"
