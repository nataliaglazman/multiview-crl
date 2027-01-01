#!/bin/bash
# Trial of job_score.sh on the PC: the cluster's folder layout, made-up codes and scans, made-up label tables. Checks that
# every part runs, that the rules find what was planted, and that no subject ID gets out. Usage: [S313_SIZE=small|full] trial_score.sh WORK
set -euo pipefail
W=$1
ROOT=/home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
C=$ROOT/$D/causal
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
rm -rf "$W"; mkdir -p "$W/$D/stage313/score" "$W/$D/adni" "$W/out"
for f in "$ROOT"/*; do n=$(basename "$f"); [ "$n" = out ] || ln -sfn "$f" "$W/$n"; done
ln -sfn "$ROOT/out/regional_pilot_20261028" "$W/out/regional_pilot_20261028"
for f in "$ROOT/$D"/*.py "$ROOT/$D/reference"; do ln -sfn "$f" "$W/$D/$(basename "$f")"; done
for n in 311 309 304 291 290 287 281 260 251 222 208 187 90; do ln -sfn "$C/stage$n" "$W/$D/stage$n"; done
cp "$C"/stage313/score/{score313.py,split313.py,stop313.py,job_score.sh} "$W/$D/stage313/score/"
# a pinned module that has changed on the PC since: take the cluster's copy, in a copy of its folder
grep '^check \$D/' "$C/stage313/score/job_score.sh" | grep -v 'stage313/' | sed 's,^check \$D/,,' | while read -r f h; do
    [ "$(sha256sum "$W/$D/$f" 2> /dev/null | cut -c1-12)" = "$h" ] && continue
    d=${f%%/*}
    if [ -L "$W/$D/$d" ]; then rm "$W/$D/$d"; mkdir "$W/$D/$d"; cp "$C/$d"/*.py "$W/$D/$d/" 2> /dev/null || true; fi
    scp -q -o BatchMode=yes "aicheadnode:/nfs/home/nglazman/crl-2/multiview-crl/$D/$f" "$W/$D/$f" < /dev/null
    echo "took the cluster's $f: $(sha256sum "$W/$D/$f" | cut -c1-12)"
done
cp "$C/stage313/warm.py" "$W/$D/stage313/"
cd "$W"
OMP_NUM_THREADS=2 PYTHONPATH=$D/stage313/score:$C/stage313/score:$D/stage311 python "$C/stage313/score/trial_make.py" "$D/adni" "$C/stage290/score.json" "${S313_SIZE:-small}"
S313_RUN=$C/stage313/score/trial_run.py S313_CROP=16 bash $D/stage313/score/job_score.sh
