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
check $H/RULES.md bd9532ddafbe
check $H/core410.py 3cd2e023d79a
check $H/new417.py 548d20dc0824
check $H/plan417.json 85971f9bbbae
check $H/exports417.json 854258e4eec9
check $D/stage228/warm.py 9a37181e57fe
check $D/code_audit.py c969414df558
check $A/bank_n4_96/bank_meta.json f98a6dd4be09
check $A/bank_n4_96/train_ids.npy 75fa26fdff79
check $A/bank_n4_96/train_t1.npy d78cc6d744c8
check $A/bank_n4_96/train_flair.npy 33127c9d722f
check $A/bank_n4_96/val_t1.npy fab3b2e8f9b2
check $A/bank_n4_96/val_flair.npy 0e9cd197f2ba
check $A/bank_n4_96/test_t1.npy 423c77ce9812
check $A/bank_n4_96/test_flair.npy d46139e260c5
check $A/stage246/extra/bank/train_ids.npy ee2fb22cacd8
check $A/stage246/extra/bank/train_t1.npy 8ad5bff2fa7f
check $A/stage246/extra/bank/train_flair.npy 7da7b074bb80
check $A/stage246/extra/bank/manifest.csv d817d6ea3cba
check $A/stage276/extra_keep.npy c1a0ce69af89
check $A/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz 8f8d0ba8fc6c
check $A/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz f0a165c58f89
check $A/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz e36dc258eb2e
check $A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s42_step20000.npz 803cb3936fd1
check $A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s1_step20000.npz 3fd67c278a25
check $A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s2_step20000.npz 09a1c980dd15
check $A/stage353/exports/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s42_step40000.npz 83002e4d6751
check $A/stage353/exports/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s1_step40000.npz 216469a0f975
check $A/stage353/exports/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s2_step40000.npz 7ffb52cc6255
check $A/stage410/starts/s42/model.pt d4345048cb47
check $A/stage410/starts/s1/model.pt 0298c9d3f982
check $A/stage410/starts/s2/model.pt c27cf3491f49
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
