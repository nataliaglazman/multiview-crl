#!/bin/bash
# Trial of job_s346.sh on the PC: the cluster's folder layout with made-up codes, people and tables. Usage: trial_s346.sh DIR/s346_NAME
set -euo pipefail
W=$1
case "$W" in /*/s346_*) ;; *) echo "the work folder must be /.../s346_..."; exit 1 ;; esac
ROOT=/home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
C=$ROOT/$D/causal
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
A=$D/adni
rm -rf "$W"; mkdir -p "$W/$D/stage336" "$W/$D/stage338" "$W/$D/stage346" "$W/$D/stage313" "$W/$D/stage315" "$W/$A/stage313/score/parts" "$W/out"
for f in "$ROOT"/*; do n=$(basename "$f"); [ "$n" = out ] || ln -sfn "$f" "$W/$n"; done
ln -sfn "$ROOT/out/regional_pilot_20261028" "$W/out/regional_pilot_20261028"
for f in "$ROOT/$D"/*.py "$ROOT/$D/reference"; do ln -sfn "$f" "$W/$D/$(basename "$f")"; done
for n in 311 309 304 291 290 287 281 260 251 222 208 187; do ln -sfn "$C/stage$n" "$W/$D/stage$n"; done
for n in 313 315; do ln -sfn "$C/stage$n/score" "$W/$D/stage$n/score"; done
mkdir "$W/$D/stage90"; cp "$ROOT/$D"/{panel_check,pool_check}.py "$W/$D/stage90/"
cp "$C"/stage336/{score336.py,swap336.py,trial336.py} "$W/$D/stage336/"
cp "$C"/stage338/{score338.py,pairs.py,trial338.py,trial_old.py,test338.py,export338.sh,untrained338.py,trial_new.py,trial_test.py} "$W/$D/stage338/"
cp "$C"/stage346/{few.py,score346.py,trial346.py,trial_old346.py} "$W/$D/stage346/"
sed -E '/^#CODES/,/^#END CODES/d; /^check \$D\/(stage(90|3[0-9]{2}|2|1)|residual)/{/stage33[68]|stage346/!d}' "$C/stage346/job_s346.sh" > "$W/$D/stage346/job_s346.sh"  # made-up codes have other checksums
cd "$W"
S3=$D/stage315/score:$D/stage313/score:$D/stage311
PYTHONPATH=$S3 python "$C/stage313/score/trial_make.py" "$A" "$C/stage290/score.json" small
rm -r "$A/bank_n4_192"
PYTHONPATH=$S3 python "$C/stage315/score/trial_make.py" "$A"
export PYTHONPATH=$D/stage346:$D/stage338:$D/stage336:$S3:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
printf '%s\n' R1 P1 P1t | xargs -P 3 -I {} python $D/stage336/trial336.py read $W/old_{}.npz --kind {} --adni "$A" > /dev/null
python $D/stage338/trial_old.py "$A" R1 $W/old_R1.npz P1 $W/old_P1.npz P1t $W/old_P1t.npz
python $D/stage346/trial_old346.py "$A" R1 "$W/old_R1.npz" P1t "$W/old_P1t.npz"
python $D/stage338/trial_new.py "$A"
# stage 338's own scorer on the made-up new runs, so that the repeat check has something to repeat
F="--adni $A --anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv"
mkdir -p "$A/stage338/test/parts"
printf '%s\n' R P Pown U | xargs -P 4 -I {} python $D/stage338/trial_test.py read "$A/stage338/test/parts/read_{}.npz" --kind {} $F
python $D/stage338/trial_test.py join "$A/stage338/test/score.json" --parts "$A/stage338/test/parts" --adni "$A"
S346_RUN=$D/stage346/trial346.py S346_PAR=4 S346_THREADS=1 bash $D/stage346/job_s346.sh
python $D/stage346/trial346.py rules $A/stage346/score.json
