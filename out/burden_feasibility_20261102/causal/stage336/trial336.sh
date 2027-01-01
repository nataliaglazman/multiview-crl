#!/bin/bash
# Trial of job_s336.sh on the PC: the cluster's folder layout with made-up codes, people and tables. Usage: trial336.sh /tmp/s336_NAME
set -euo pipefail
W=$1
case "$W" in /tmp/s336_*) ;; *) echo "the work folder must be /tmp/s336_..."; exit 1 ;; esac
ROOT=/home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
C=$ROOT/$D/causal
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
A=$D/adni
rm -rf "$W"; mkdir -p "$W/$D/stage336" "$W/$D/stage313" "$W/$D/stage315" "$W/$A/stage313/score/parts" "$W/out"
for f in "$ROOT"/*; do n=$(basename "$f"); [ "$n" = out ] || ln -sfn "$f" "$W/$n"; done
ln -sfn "$ROOT/out/regional_pilot_20261028" "$W/out/regional_pilot_20261028"
for f in "$ROOT/$D"/*.py "$ROOT/$D/reference"; do ln -sfn "$f" "$W/$D/$(basename "$f")"; done
for n in 311 309 304 291 290 287 281 260 251 222 208 187; do ln -sfn "$C/stage$n" "$W/$D/stage$n"; done
for n in 313 315; do ln -sfn "$C/stage$n/score" "$W/$D/stage$n/score"; done
mkdir "$W/$D/stage90"; cp "$ROOT/$D"/{panel_check,pool_check}.py "$W/$D/stage90/"
cp "$C"/stage336/{score336.py,swap336.py,trial336.py} "$W/$D/stage336/"
sed -E '/^#CODES/,/^#END CODES/d; /^check \$D\/stage(90|3[0-9]{2}|2|1)|^check \$D\/residual/{/stage336/!d}' "$C/stage336/job_s336.sh" > "$W/$D/stage336/job_s336.sh"  # made-up codes have other checksums
cd "$W"
S3=$D/stage315/score:$D/stage313/score:$D/stage311
PYTHONPATH=$S3 python "$C/stage313/score/trial_make.py" "$A" "$C/stage290/score.json" small
rm -r "$A/bank_n4_192"
PYTHONPATH=$S3 python "$C/stage315/score/trial_make.py" "$A"
python - "$A" <<'PY'
import sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1]) / "bank_n4_96"; root.mkdir(parents=True, exist_ok=True)
print("made-up image components are tested in the trial of the real function on the cluster only")
PY
export PYTHONPATH=$D/stage336:$S3:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
# stage 313's own reads on the same made-up people, for the gate
for k in R1 P1 P1t; do for h in T1 FLAIR; do echo "$k $h"; done; done | xargs -P 3 -L 1 bash -c 'python '"$C"'/stage336/trial_ref.py '"$A"'/stage313/score/parts/read_$0_$1.npz $0 $1 '"$A"
S336_RUN=$D/stage336/trial336.py S336_PAR=3 S336_THREADS=1 bash $D/stage336/job_s336.sh
python $D/stage336/score336.py rules $A/stage336/score.json | cut -c1-260
