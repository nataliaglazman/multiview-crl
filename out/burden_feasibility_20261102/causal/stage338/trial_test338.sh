#!/bin/bash
# Trial of job_test338.sh on the PC: the cluster's folder layout with made-up codes, people and tables. Usage: trial_test338.sh /tmp/s338_NAME
set -euo pipefail
W=$1
case "$W" in /tmp/s338_*) ;; *) echo "the work folder must be /tmp/s338_..."; exit 1 ;; esac
ROOT=/home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
C=$ROOT/$D/causal
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
A=$D/adni
rm -rf "$W"; mkdir -p "$W/$D/stage336" "$W/$D/stage338" "$W/$D/stage313" "$W/$D/stage315" "$W/$A/stage313/score/parts" "$W/out"
for f in "$ROOT"/*; do n=$(basename "$f"); [ "$n" = out ] || ln -sfn "$f" "$W/$n"; done
ln -sfn "$ROOT/out/regional_pilot_20261028" "$W/out/regional_pilot_20261028"
for f in "$ROOT/$D"/*.py "$ROOT/$D/reference"; do ln -sfn "$f" "$W/$D/$(basename "$f")"; done
for n in 311 309 304 291 290 287 281 260 251 222 208 187; do ln -sfn "$C/stage$n" "$W/$D/stage$n"; done
for n in 313 315; do ln -sfn "$C/stage$n/score" "$W/$D/stage$n/score"; done
mkdir "$W/$D/stage90"; cp "$ROOT/$D"/{panel_check,pool_check}.py "$W/$D/stage90/"
cp "$C"/stage336/{score336.py,swap336.py,trial336.py} "$W/$D/stage336/"
cp "$C"/stage338/{score338.py,pairs.py,trial338.py,trial_old.py,test338.py,export338.sh,untrained338.py,trial_new.py,trial_test.py} "$W/$D/stage338/"
sed -E '/^#CODES/,/^#END CODES/d; /^check \$D\/(stage(90|3[0-9]{2}|2|1)|residual)/{/stage33[68]/!d}' "$C/stage338/job_test338.sh" > "$W/$D/stage338/job_test338.sh"  # made-up codes have other checksums
cd "$W"
S3=$D/stage315/score:$D/stage313/score:$D/stage311
PYTHONPATH=$S3 python "$C/stage313/score/trial_make.py" "$A" "$C/stage290/score.json" small
rm -r "$A/bank_n4_192"
PYTHONPATH=$S3 python "$C/stage315/score/trial_make.py" "$A"
export PYTHONPATH=$D/stage338:$D/stage336:$S3:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
printf '%s\n' R1 P1 P1t | xargs -P 3 -I {} python $D/stage336/trial336.py read /tmp/s338_old_{}.npz --kind {} --adni "$A" > /dev/null
python $D/stage338/trial_old.py "$A" R1 /tmp/s338_old_R1.npz P1 /tmp/s338_old_P1.npz P1t /tmp/s338_old_P1t.npz
python $D/stage338/trial_new.py "$A"
S338_RUN=$D/stage338/trial_test.py S338_PAR=4 S338_THREADS=1 bash $D/stage338/job_test338.sh
sed -i 's/"measures": 9/"measures": 192/' $A/stage338/test/score.json  # the trial's own check would stop here
python $D/stage338/trial_test.py rules $A/stage338/test/score.json | cut -c1-230
