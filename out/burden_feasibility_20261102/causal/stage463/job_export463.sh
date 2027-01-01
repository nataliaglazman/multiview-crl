#!/bin/bash
# Stage 463 (rules: causal/stage463/NOTES.md), the GPU job: the codes of 8 networks for stage 425's people. Nothing is trained; written by make_jobs463.py.
# Files with one row a person stay in adni/stage463 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the networks that are finished.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage463 H=$D/stage463
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
check $D/stage384/export384.py 45f8d9f841ec
check $A/stage276/extra192/train_ids.npy ee2fb22cacd8
check $A/stage246/extra/bank/train_ids.npy ee2fb22cacd8
check $A/bank_n4_192/train_ids.npy 75fa26fdff79
check $A/bank_n4_192/val_ids.npy 2c84afdfa704
check $A/bank_n4_192/test_ids.npy 110f6930ec07
check $A/bank_n4_96/train_ids.npy 75fa26fdff79
check $A/bank_n4_96/val_ids.npy 2c84afdfa704
check $A/bank_n4_96/test_ids.npy 110f6930ec07
check $A/stage418n2/a/bank_n4_96/train_ids.npy 0b8d20cb87f3
check $A/stage418n2/a/bank_n4_96/val_ids.npy e8d375b1168a
check $A/stage418n2/a/bank_n4_96/test_ids.npy 56f0ee5613c7
check $A/stage418n2/b/bank_n4_96/train_ids.npy bb97fa05d180
check $A/stage418n2/b/bank_n4_96/val_ids.npy e8d375b1168a
check $A/stage418n2/b/bank_n4_96/test_ids.npy 5980f1b748ae
check $A/bank_n4_192/bank_meta.json 77a269463387
check $A/bank_n4_96/bank_meta.json f98a6dd4be09
check $A/stage418n2/a/bank_n4_96/bank_meta.json f98a6dd4be09
check $A/stage418n2/b/bank_n4_96/bank_meta.json f98a6dd4be09
check $A/stage276/extra_keep.npy c1a0ce69af89
check $A/stage425/people.npz c1e0e29cc150
check $A/stage438/exports/adni_n4_96_s438a_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz 1d8ef1cfbdc4
check $A/stage438/exports/adni_n4_96_s438a_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz ab9f98897669
check $A/stage438/exports/adni_n4_96_s438b_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz 49870b6e8242
check $A/stage438/exports/adni_n4_96_s438b_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz 2e51074154d0
check $A/stage438/exports/adni_n4_96_s438a_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s42_step40000.npz ca2a68bb401d
check $A/stage438/exports/adni_n4_96_s438a_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s1_step40000.npz ad943a27b59b
check $A/stage438/exports/adni_n4_96_s438b_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s42_step40000.npz e99571d466f5
check $A/stage438/exports/adni_n4_96_s438b_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s1_step40000.npz 2c6f37754b3f
check $H/NOTES.md 18ed701b94ce
check $H/netlist.py 076a5442999d
check $H/export463.py 97552c42a3df
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
echo "$(date '+%F %T') START stage 463 export on $(hostname); rules sha256 $(sha256sum "$H/NOTES.md" | cut -c1-64)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$H:$D/stage384:$D:out/regional_pilot_20261028/shim:.
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"export463": "stage463", "netlist": "stage463", "export384": "stage384"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
python "$H/export463.py" --adni "$A" --out "$O" --limit 3600 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE export"
