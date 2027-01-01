#!/bin/bash
# Stage 465 (rules: causal/stage465/NOTES.md), the GPU job: the 8 mm layer and the codes of 15 networks for stage 425's people. Nothing is trained; written by make_jobs465.py.
# Files with one row a person stay in adni/stage465 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the networks that are finished.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage465 H=$D/stage465
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
check $D/stage384/export384.py 45f8d9f841ec
check $D/stage313/warm.py dce3bcec9fd4
check $D/stage330/maps330.npz 2b634e72aabc
check $D/stage330/window330.py 4ae52d88c660
check $D/stage367/one367.py d7e7f2c1be26
check $D/stage400/export400.py 046193e35a76
check $D/stage406/export406.py 33e2d72541cd
check $A/stage212/parcels212.npz 9d7f0db99139
check $A/bank_n4_96/train_ids.npy 75fa26fdff79
check $A/bank_n4_96/val_ids.npy 2c84afdfa704
check $A/bank_n4_96/test_ids.npy 110f6930ec07
check $A/bank_n4_96/bank_meta.json f98a6dd4be09
check $A/stage246/extra/bank/train_ids.npy ee2fb22cacd8
check $A/stage276/extra192/train_ids.npy ee2fb22cacd8
check $A/stage425/people.npz c1e0e29cc150
check $A/stage437/ids.npy 4536ed32a42e
check $A/stage437/n42.npz 990d2fcfc3d2
check $A/stage437/t42.npz 870c3c92f444
check $A/stage437/s42.npz c391a5a6d462
check $A/stage437/q42.npz c8c1c771b7ec
check $A/stage437/u42.npz 4536ca35b57d
check $A/stage460/codes/t42.npz 10494e01e1b3
check $A/stage460/codes/u42.npz 43ffc7c323a8
check $A/stage460/codes/p42.npz 2966662ef139
check $A/stage460/codes/q42.npz 1bf5d65e9503
check $A/stage437/n1.npz 78abf72369cc
check $A/stage437/t1.npz 87cd8a4620b4
check $A/stage437/s1.npz 3835c3a61265
check $A/stage437/q1.npz c3f616e4ec54
check $A/stage437/u1.npz 8f6f72046b5d
check $A/stage460/codes/t1.npz 2a67bad780a7
check $A/stage460/codes/u1.npz c4c6264bf880
check $A/stage460/codes/p1.npz 86f9a59f167b
check $A/stage460/codes/q1.npz 5aeb06c186f9
check $A/stage437/n2.npz e495d923d9bb
check $A/stage437/t2.npz 32bbbd6433be
check $A/stage437/s2.npz 6b652832acb7
check $A/stage437/q2.npz ebed4e97a272
check $A/stage437/u2.npz c450a4db638a
check $A/stage460/codes/t2.npz 40cbba0d372d
check $A/stage460/codes/u2.npz 619f9db4e876
check $A/stage460/codes/p2.npz f62bdde6d13e
check $A/stage460/codes/q2.npz 6321aa3ecde2
check $H/NOTES.md 5cbf39c6c9c5
check $H/netlist.py ab281913a36e
check $H/export463.py 97552c42a3df
check $H/export465.py dd48ee6c56c3
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
echo "$(date '+%F %T') START stage 465 export on $(hostname); rules sha256 $(sha256sum "$H/NOTES.md" | cut -c1-64)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$H:$D/stage406:$D/stage400:$D/stage384:$D/stage313:$D/stage367:$D/stage330:$D/stage256:$D/stage252:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"export465": "stage465", "export463": "stage465", "netlist": "stage465", "export384": "stage384", "export406": "stage406", "export400": "stage400", "warm": "stage313", "window330": "stage330"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
python "$H/export465.py" --adni "$A" --out "$O" --limit 3600 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE export"
