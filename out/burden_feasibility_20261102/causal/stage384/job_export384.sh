#!/bin/bash
# Stage 384 (rules: causal/stage384/NOTES.md), the GPU job: the layer before the codes, and public networks' features. Nothing is trained; written by make_jobs384.py.
# Files with one row a person stay in adni/stage384 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage384 H=$D/stage384
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
check $H/rules_frozen.md 130478c69026
check $H/export384.py 45f8d9f841ec
check $H/nets384.py 3fe87bacef87
check $D/stage367/one367.py d7e7f2c1be26
check $D/stage330/window330.py 4ae52d88c660
check $D/stage330/maps330.npz 2b634e72aabc
check $D/stage252/score252.py 446320d22ac5
check $D/stage252/nets252.py c5fcb57eb542
check $D/stage212/score212.py 7f2c4d3fe3f9
check $D/stage190/score190.py b606ae63b9db
check $H/networks/om_simclr.pt 24010c9bf976
check $H/networks/om_voco.pt 33a1e03907ae
check $H/networks/om_mae.pt 1e14a027762e
check $H/networks/om_s3d.pt 3352452c5cfc
check $H/networks/parity384.json df4c83bbbda9
check $D/stage252/networks/simclr.pt 52ced4b70639
check $D/stage252/networks/resenc_twin.pt 18263f9840f5
check $D/stage252/networks/parity252.json a0e7f81ab5fc
check $A/stage256/simclr_box_features.npz 3baf0cde7a0f
check $A/stage212/parcels212.npz 9d7f0db99139
check $A/bank_n4_192/bank_meta.json 77a269463387
check $A/bank_n4_96/bank_meta.json f98a6dd4be09
check $A/stage330/joined/F16_s42.npz 8e14e1679c13
check $A/stage330/joined/F16_s1.npz 728fb4f9e34c
check $A/stage330/joined/F16_s2.npz 7fa6fdb5dec1
check $A/stage352/joined/Ap_s42.npz ce88f95a1a57
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
echo "$(date '+%F %T') START stage 384 export on $(hostname); rules sha256 $(sha256sum "$H/rules_frozen.md" | cut -c1-64)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$H:$D/stage367:$D/stage330:$D/stage256:$D/stage252:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'export384': 'stage384', 'nets384': 'stage384', 'nets252': 'stage252', 'one367': 'stage367', 'window330': 'stage330', 'score252': 'stage252', 'score212': 'stage212', 'score190': 'stage190'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
python "$H/export384.py" --adni "$A" --nets384 "$H/networks" --nets252 "$D/stage252/networks" --out "$O" --limit 10200 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE export"
