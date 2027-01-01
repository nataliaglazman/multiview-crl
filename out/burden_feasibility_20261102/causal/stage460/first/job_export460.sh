#!/bin/bash
# Stage 460 (rules: causal/stage460/NOTES.md), the GPU job: the codes of 24 saved networks for stage 425's people. Nothing is trained; written by make_jobs460.py.
# Files with one row a person stay in adni/stage460 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the networks that are finished.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage460 H=$D/stage460
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
check $D/stage384/export384.py 45f8d9f841ec
check $A/stage246/extra/bank/train_ids.npy ee2fb22cacd8
check $A/stage276/extra192/train_ids.npy ee2fb22cacd8
check $A/bank_n4_96/test_ids.npy 110f6930ec07
check $A/bank_n4_192/test_ids.npy 110f6930ec07
check $A/bank_n4_96/bank_meta.json f98a6dd4be09
check $A/bank_n4_192/bank_meta.json 77a269463387
check $A/stage276/extra_keep.npy c1a0ce69af89
check $A/stage425/people.npz c1e0e29cc150
check $A/stage427/exports/adni_n4_192_codebatch_predict0_own256share_c512_20k_j3_aerecon5_scanonly_s42_step20000.npz 9d01e1a4a46b
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz 68917113942e
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256share_c512_20k_j1p5_aerecon_scanonly_s42_step20000.npz 019bbdb3e3d4
check $A/stage415/exports/adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz bf05f410c945
check $A/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz 8f8d0ba8fc6c
check $A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s42_step20000.npz 803cb3936fd1
check $A/stage404/exports/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz 27af9ec65fd5
check $A/stage353/exports/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s42_step40000.npz 83002e4d6751
check $A/stage427/exports/adni_n4_192_codebatch_predict0_own256share_c512_20k_j3_aerecon5_scanonly_s1_step20000.npz 17dba6e751ce
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz 87f0fb8bf02d
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256share_c512_20k_j1p5_aerecon_scanonly_s1_step20000.npz 59127576dec5
check $A/stage415/exports/adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz 4e1440a65ce2
check $A/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz f0a165c58f89
check $A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s1_step20000.npz 3fd67c278a25
check $A/stage404/exports/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz 947c06e97992
check $A/stage353/exports/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s1_step40000.npz 216469a0f975
check $A/stage427/exports/adni_n4_192_codebatch_predict0_own256share_c512_20k_j3_aerecon5_scanonly_s2_step20000.npz 98d748f2fd4b
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz 1af4fd1f3766
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256share_c512_20k_j1p5_aerecon_scanonly_s2_step20000.npz 8b55b1864066
check $A/stage415/exports/adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz 68434f85f7c0
check $A/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz e36dc258eb2e
check $A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s2_step20000.npz 09a1c980dd15
check $A/stage404/exports/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz 91df82ddcfa4
check $A/stage353/exports/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s2_step40000.npz 7ffb52cc6255
check $H/NOTES.md 3268efeb5ee4
check $H/nets460.py 2a69d615ed69
check $H/export460.py 93e777bcbad8
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
echo "$(date '+%F %T') START stage 460 export on $(hostname); rules sha256 $(sha256sum "$H/NOTES.md" | cut -c1-64)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$H:$D/stage384:$D:out/regional_pilot_20261028/shim:.
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"export460": "stage460", "nets460": "stage460", "export384": "stage384"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
python "$H/export460.py" --adni "$A" --out "$O" --limit 3600 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE export"
