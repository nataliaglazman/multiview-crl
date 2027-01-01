#!/bin/bash
# Stage 409: the whole job on made-up people, processor only.   bash trial409.sh WORK N_TRAIN N_VAL N_TEST BANK
set -uo pipefail
C=$(cd "$(dirname "$0")/.." && pwd) W=${1:?}; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }
echo 600 > /proc/self/oom_score_adj
D=out/burden_feasibility_20261102; mkdir -p "$W/$D/adni" "$W/out/regional_pilot_20261028"; cd "$W" || exit 1
cp -r "$C/../../regional_pilot_20261028/shim" out/regional_pilot_20261028/ 2> /dev/null || echo "no shim here"
for s in 355 345 343 340 330 317 305 281 260 222 251 187 288 384 90; do [ -d "$C/stage$s" ] && mkdir -p "$D/stage$s" && cp "$C/stage$s"/*.py "$D/stage$s/"; done
for p in data models training utils eval; do ln -s "$(cd "$C/../../.." && pwd)/$p" "$p"; done
cp "$C"/../*.py "$D/"; [ -e "$D/stage90/panel_check.py" ] || { mkdir -p "$D/stage90"; cp "$C/../panel_check.py" "$D/stage90/"; }
cp -r ~/s355_mock4/checkout/$D/reference "$D/"
mkdir "$D/stage364" "$D/stage409b"; cp "$C"/stage409/{RULES.md,layers409.py,windows409.py,recount409.py,job409.sh,mock409.py} "$D/stage409b/"
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export S409_TRAIN=$2 S409_PROCS=${S409_PROCS:-4}
P=$D/stage409b; for s in 355 345 343 340 330 317 305 281 260 222 251 187 288 384 90; do P=$P:$D/stage$s; done
PYTHONPATH=$P:$D:out/regional_pilot_20261028/shim:. python -c "import panel_check, read384, score305" || exit 1
PYTHONPATH=$P:$D:out/regional_pilot_20261028/shim:. python "$D/stage409b/mock409.py" "$D/adni" "$2" "$3" "$4" "$5" || exit 1
(cd "$D/adni/stage355" && sha256sum bank_spots32/* bank_spots32x4/*) > "$D/stage364/banks.sha256"
sed -i "s/banks.sha256:[0-9a-f]*/banks.sha256:$(sha256sum "$D/stage364/banks.sha256" | cut -c1-12)/" "$D/stage409b/job409.sh"
(cd "$D/stage409b" && sha256sum RULES.md layers409.py windows409.py recount409.py job409.sh > frozen.sha256)
echo "WORLD READY"
[ -n "${ONLY_WORLD:-}" ] || bash "$D/stage409b/job409.sh"
