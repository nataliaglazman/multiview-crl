#!/bin/bash
# Stage 406 (rules: causal/stage406/rules_frozen.md), the GPU job: the codes and inner layers of thirty whole-brain networks. Nothing is trained; written by make_jobs406.py.
# Files with one row a person stay in adni/stage406 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage406 H=$D/stage406
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
check $H/rules_frozen.md 1a689070b183
check $H/export406.py 33e2d72541cd
check $D/stage400/export400.py 046193e35a76
check $D/stage384/export384.py 45f8d9f841ec
check $D/stage313/warm.py dce3bcec9fd4
check $A/stage384/ids.npy 4536ed32a42e
check $D/stage367/one367.py d7e7f2c1be26
check $D/stage330/window330.py 4ae52d88c660
check $D/stage330/maps330.npz 2b634e72aabc
check $A/stage212/parcels212.npz 9d7f0db99139
check $A/bank_n4_192/bank_meta.json 77a269463387
check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42_step16k.npz 8692c5af8675
check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s1_step10k.npz 2a2a2f66e123
check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s2_step12k.npz 3a5f6d91ff55
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s3_step16000.npz 34791dc633f3
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s4_step12000.npz f486cf66ec7a
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s5_step16000.npz f4927640d339
check $A/stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42_step20k.npz e8bf61fdcb94
check $A/stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s1_step20k.npz 6f381b40e77e
check $A/stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s2_step20k.npz b732de19d0fd
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s42_step16000.npz c4cc77fb4f26
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s1_step10000.npz 5c6fc88bea08
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s2_step12000.npz 114819a51d38
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s3_step16000.npz 9dca23a00d15
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s4_step12000.npz 8259e44bc11a
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s5_step16000.npz c73e7cc31f89
check $A/stage344/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s42_step20000.npz 5cc6881228cb
check $A/stage344/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s1_step20000.npz 87b7ac442339
check $A/stage344/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s2_step20000.npz a7bf4a680348
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
echo "$(date '+%F %T') START stage 406 export on $(hostname); rules sha256 $(sha256sum "$H/rules_frozen.md" | cut -c1-64)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$H:$D/stage400:$D/stage384:$D/stage313:$D/stage367:$D/stage330:$D/stage256:$D/stage252:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"export406": "stage406", "export400": "stage400", "export384": "stage384", "warm": "stage313", "window330": "stage330"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
python "$H/export406.py" --adni "$A" --out "$O" --limit 2700 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE export"
