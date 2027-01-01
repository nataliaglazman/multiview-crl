#!/bin/bash
# Trial of stage 315's job_score.sh on the PC: the cluster's folder layout, made-up codes and label tables. Checks that every
# part runs, that the rules find what was planted, and that no subject ID gets out. Usage: trial_score.sh WORK
# (WORK in /tmp). Stage 313's trial_score.sh, adapted.
set -euo pipefail
W=$1
case "$W" in /tmp/s315_*) ;; *) echo "the work folder must be /tmp/s315_..."; exit 1 ;; esac
ROOT=/home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
C=$ROOT/$D/causal
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
A=$D/adni
if [ "${ONLY_JOB:-0}" = 0 ]; then  # ONLY_JOB=1: the folder is there already; make this stage's data and run the job again
rm -rf "$W"; mkdir -p "$W/$D/stage313/score" "$W/$D/stage315/score" "$W/$D/adni/stage313/score/parts" "$W/out"
for f in "$ROOT"/*; do n=$(basename "$f"); [ "$n" = out ] || ln -sfn "$f" "$W/$n"; done
ln -sfn "$ROOT/out/regional_pilot_20261028" "$W/out/regional_pilot_20261028"
for f in "$ROOT/$D"/*.py "$ROOT/$D/reference"; do ln -sfn "$f" "$W/$D/$(basename "$f")"; done
for n in 311 309 304 291 290 287 281 260 251 222 208 187 90; do ln -sfn "$C/stage$n" "$W/$D/stage$n"; done
cp "$C"/stage313/score/{score313.py,split313.py,stop313.py} "$W/$D/stage313/score/"
cp "$C"/stage315/score/{score315.py,job_score.sh} "$W/$D/stage315/score/"
# a pinned module that has changed on the PC since: take the cluster's copy, in a copy of its folder
grep '^check \$D/' "$C/stage315/score/job_score.sh" | grep -v -E 'stage31[35]/' | sed 's,^check \$D/,,' | while read -r f h; do
    [ "$(sha256sum "$W/$D/$f" 2> /dev/null | cut -c1-12)" = "$h" ] && continue
    d=${f%%/*}
    if [ -L "$W/$D/$d" ]; then rm "$W/$D/$d"; mkdir "$W/$D/$d"; cp "$C/$d"/*.py "$W/$D/$d/" 2> /dev/null || true; fi
    scp -q -o BatchMode=yes "aicheadnode:/nfs/home/nglazman/crl-2/multiview-crl/$D/$f" "$W/$D/$f" < /dev/null
    echo "took the cluster's $f: $(sha256sum "$W/$D/$f" | cut -c1-12)"
done
cd "$W"
A=$D/adni; S3=$D/stage313/score:$D/stage311
PYTHONPATH=$S3 python "$C/stage313/score/trial_make.py" "$A" "$C/stage290/score.json" small
rm -r "$A/bank_n4_192"  # made-up scans; nothing here reads them
# stage 313's own reads, which its job leaves behind
MAIN=$S3:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
export MAIN A C W
part() { PYTHONPATH=$MAIN python "$C/stage313/score/trial_run.py" read "$A/stage313/score/parts/read_$1_$2.npz" --kind "$1" --how "$2" --adni "$A" > "$W/read313_$1_$2.log" 2>&1 || echo "FAILED stage 313 read $1 $2"; }
export -f part
for k in R1 P1 P1t R256 R128 R64; do for h in both T1 FLAIR average; do echo "$k $h"; done; done | xargs -P 3 -L 1 bash -c 'part "$@"' _
echo '{}' > "$A/stage313/score/score.json"
echo "$(date '+%F %T') stage 313's part of the trial is ready"
fi
cd "$W"
cp "$C"/stage315/score/{score315.py,job_score.sh} "$W/$D/stage315/score/"
rm -rf "$A/stage315"
PYTHONPATH=$D/stage315/score:$D/stage313/score:$D/stage311 python "$C/stage315/score/trial_make.py" "$A"
S315_RUN=$C/stage315/score/trial_run.py S315_PROCS=3 S315_PAR=3 S315_THREADS=1 bash $D/stage315/score/job_score.sh
