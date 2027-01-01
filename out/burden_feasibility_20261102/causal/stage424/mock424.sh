#!/bin/bash
# Stage 424: the training and choosing job scripts themselves on made-up scans in a folder laid out like the cluster's checkout (after stage 404's mock404.sh).
#   bash mock424.sh WORK CODE BANK   (CODE: a copy of the cluster's code; BANK: world424.py's scans)
# The saved runs' stand-ins are made by stage 353's and stage 404's own job scripts; then E, F and H (E and H are killed after a save and started again), F on a card that is too small, the choice, final runs
# and the refusals. One process at a time on the graphics card, at most S424_CAP GB.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 CODE=$2 BANK=$3
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 S424_CAP=${S424_CAP:-1.4}
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R" "$M/out/regional_pilot_20261028" "$W/bin"
cp -r "$CODE"/. "$R/"; rm -rf "${R:?}/adni"; mkdir -p "$R"/{stage424,stage404,stage353}
cp "$C"/stage424/{RULES.md,saved424.txt,tune424.py,job_train424.sh,job_cpu424.sh} "$R/stage424/"
cp "$C"/stage404/{RULES.md,tune404.py,whole404.py,warm.py,job_train404.sh,job_cpu404.sh} "$R/stage404/"; cp "$C"/stage353/{tune353.py,whole353.py,warm.py,job_train353.sh,job_cpu353.sh} "$R/stage353/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do [ -e "$M/$p" ] || ln -s "$ROOT/$p" "$M/$p"; done
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage424; mkdir -p "$A"/{runs,logs}
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv; do
    mkdir -p "$A/$(dirname $f)"; echo made-up > "$A/$f"
    sed -i "s#adni/$f:[0-9a-f]*#adni/$f:$(sha256sum "$A/$f" | cut -c1-12)#" "$D"/stage353/job_cpu353.sh "$D"/stage404/job_cpu404.sh "$D"/stage424/job_cpu424.sh
done
cp -r "$BANK" "$A/bank_n4_96"
cp "$C/stage424/cap424.py" "$W/bin/"  # alone there: a script's own folder comes first on the path
JOBPATH=$M/$D/stage353:$M/$D/stage304/quick:$M/$D/stage281:$M/$D/stage187:$M/$D/stage260:$M/$D/stage90:$M/$D:$M/out/regional_pilot_20261028/shim:$M
cat > "$W/bin/python" <<EOT
#!/bin/bash
case "\$1 \${2:-}" in
    *whole333.py" train" | *whole353.py" train" | *whole404.py" train" | *export228.py" "*) exec $PY $W/bin/cap424.py "\$@" ;;
    *tune353.py" prep" | *tune353.py" choose" | *tune404.py" choose" | *tune424.py" choose") exec $PY $C/stage424/world424.py driver "\$@" ;;
    *tune353.py" "* | *tune404.py" "* | *tune424.py" "*) PYTHONPATH=$JOBPATH exec $PY $C/stage424/world424.py driver "\$@" --bank2 $A/bank_n4_96 ;;
esac
exec $PY "\$@"
EOT
chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S353_TUNE_STEPS=100 S353_STEPS=100 S353_EXPORTS=100
for s in S353 S404 S424; do export ${s}_EVERY=50 ${s}_SAVE=10 ${s}_REBUILD=20 ${s}_PAUSE=1 ${s}_STEPS=100; done
export S424_LONG=100 S424_LOOK=1
SHIM=out/regional_pilot_20261028/shim:.
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5)
last() { tail -n 1 | cut -c21-290; }
job() { bash "$D/stage424/job_train424.sh" "$@" 2>&1; }
echo "== the saved runs' stand-ins, by stage 353's and 404's own jobs"
bash "$D/stage353/job_cpu353.sh" prep | last
base=adni_n4_96_codebatch_predict0_c512_20k_j1p5
for w in aeenc aerecon; do
    PYTHONPATH=$D/stage301:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage333/whole333.py" train "$A/bank_n4_96" "$A/runs/${base}_${w}_scanonly_s42" cold 100 50 "${FLAGS[@]}" --code-batches 20 --code-neighbours 31 $([ $w = aeenc ] || echo --recon-only) --resume-every 10 \
        > "$A/logs/${base}_${w}_scanonly_s42.log" 2>&1; echo "$w: $(tail -n 2 "$A/logs/${base}_${w}_scanonly_s42.log" | head -n 1 | cut -c1-120)"
done
for x in A B C; do bash "$D/stage353/job_train353.sh" tune $x 42 2>&1 | last; done
$PY - "$A" <<'END' # C's made-up code is given what the measures are made of, so that stage 353's own rule chooses C, as it did
import json, sys, numpy as np
A = sys.argv[1]; f = f"{A}/stage353/exports/tune_C_100.npz"; import os; f = os.path.realpath(f)
d, latent = dict(np.load(f)), json.load(open(f"{A}/bank_n4_96/latent.json"))
for s in ("train", "val", "test"):
    d[f"code_{s}"] = np.stack([np.tile(np.array([latent[p] for p in d[f"ids_{s}"]], np.float32), 26)[:, :512]] * 2)
np.savez(f, **d)
END
bash "$D/stage353/job_cpu353.sh" choose | tail -n 2 | cut -c1-200
bash "$D/stage353/job_train353.sh" final C 42 2>&1 | last
for x in A B C D; do bash "$D/stage404/job_train404.sh" tune $x 42 2>&1 | last; done
bash "$D/stage404/job_cpu404.sh" | tail -n 2 | cut -c1-200
echo D > "$A/stage404/CHOICE"; bash "$D/stage404/job_train404.sh" final D 42 2>&1 | last
$PY - "$A" "$D" <<'END' # as step 20,000's and 40,000's files; the saved list with the stand-ins' checksums
import hashlib, json, os, re, sys
from pathlib import Path
A, D = map(Path, sys.argv[1:]); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
for f, s in (("stage404/exports/tune_D", 20000), *((f"stage353/exports/tune_{x}", 20000) for x in "ABC")):
    os.symlink(os.path.basename(f) + "_100.npz", A / f"{f}_{s}.npz")
lines = [l.split()[0] for l in (D / "stage424/saved424.txt").read_text().splitlines()]
(D / "stage424/saved424.txt").write_text("".join(f"{f} {sha(A / f) if (A / f).exists() else '000000000000'}\n" for f in lines))
for j in ("job_train424.sh", "job_cpu424.sh"):
    p = D / "stage424" / j; p.write_text(re.sub(r"stage424/saved424.txt:\w+", f"stage424/saved424.txt:{sha(D / 'stage424/saved424.txt')}", p.read_text()))
END
echo "== stage 424"
job final E 42 999 | last   # refused: nothing is chosen yet
killed() { # ARM: started, killed after a save, started again
    local x=$1 pid run i
    setsid bash "$D/stage424/job_train424.sh" tune $x 42 3000 > "$W/$x.log" 2>&1 & pid=$!
    run=$(case $x in E) echo codebatch_b128 aeenc ;; F) echo codebatch_b256 aeenc ;; H) echo uniform_lr3e4_b64 aerecon ;; esac)
    run=$O/runs/adni_n4_96_s424tune_${run% *}_predict0_c512_20k_j1p5_${run#* }_scanonly_s42
    for i in $(seq 6000); do [ -e "$run/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    pkill -9 -s $pid; wait $pid 2> /dev/null; sleep 1
    echo "stopped $x; saves: $(ls "$run/resume.pt" 2> /dev/null | wc -l), its processes left: $(pgrep -s $pid | wc -l), seconds counted: $(cat "$O/seconds_tune_$x")"
    job tune $x 42 3000 >> "$W/$x.log"; grep -a "MiB\|JOB" "$W/$x.log" | grep -v START | cut -c1-330
    echo "resume lines in $x's log: $(grep -ac '^resumed at step' "$O/logs/$(basename "$run").log")"
}
killed E; killed H
echo "== F on a card that is too small (a real out-of-memory error under a lower cap)"
S424_CAP=0.15 job tune F 42 3000 | tail -n 3 | cut -c1-330; ls "$O" | grep -c DROPPED_F; job tune F 42 3000 | last
bash "$D/stage424/job_cpu424.sh" F | cut -c1-270 | tee "$W/choose_noF.log"
mkdir "$W/noF"; mv "$O"/{DONE_choose,choice.json,CHOICE_contrastive,CHOICE_autoencoder,DROPPED_F} "$W/noF/" 2> /dev/null; mv "$O"/runs/*b256* "$O"/logs/*b256* "$O"/seconds_tune_F "$W/noF/"
echo "== E on the same card is a failed job"; mkdir -p "$W/oomE"; cp "$O/DONE_tune_E" "$W/oomE/"; mv "$O/DONE_tune_E" "$W/oomE/x"; mv "$O"/runs/*tune_codebatch_b128* "$O"/logs/*tune_codebatch_b128* "$W/oomE/"
S424_CAP=0.15 job tune E 42 3000 | last; mv "$O"/runs/*tune_codebatch_b128* "$W/oomE/small_run" 2> /dev/null; mv "$O"/logs/*tune_codebatch_b128* "$W/oomE/small.log"; mv "$W"/oomE/adni*s42 "$O/runs/"; mv "$W"/oomE/adni*.log "$O/logs/"; mv "$W/oomE/x" "$O/DONE_tune_E"
echo "== a limit of seconds"; job tune F 42 8 | last; mv "$O"/runs/*b256* "$W/oomE/limit_run" 2> /dev/null; mv "$O"/logs/*b256* "$W/oomE/limit.log" 2> /dev/null; rm -f "$O/seconds_tune_F"
echo "== F as it should be"; bash "$D/stage424/job_cpu424.sh" F | last; job tune F 42 3000 | grep "MiB\|JOB" | grep -v START | cut -c1-330
bash "$D/stage424/job_cpu424.sh" F | cut -c1-270
con=$(cat "$O/CHOICE_contrastive" 2> /dev/null) auto=$(cat "$O/CHOICE_autoencoder" 2> /dev/null); echo "chosen ${con:-none} ${auto:-none}"
echo "== final runs (the choice files are set by hand for this rehearsal alone)"
mkdir -p "$W/chosen"; cp "$O"/CHOICE_* "$W/chosen/" 2> /dev/null; echo E > "$O/CHOICE_contrastive"; echo C > "$O/CHOICE_autoencoder"
job final F 42 3000 | last; job final H 42 3000 | last; job final D 42 3000 | last
echo H > "$O/CHOICE_autoencoder"
job final E 42 3000 | last; job final H 42 3000 | last
before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); job final E 42 3000 | last; job tune H 42 3000 | last
[ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a second start changes nothing"
job tune A 42 99 | last; job tune E 1 99 | last; job final E 3 99 | last; job tune E 42 | last; job final E 1 3000 | last
echo "folders outside stage424 touched by this stage's jobs: $(ls -d "$A"/runs/*s424* "$A"/logs/*s424* 2> /dev/null | wc -l)"
echo "== unbroken runs"
for x in E H; do
    case $x in E) more=(--code-batches 20 --code-neighbours 127 --batch-size 128) ;; H) more=(--uniform --lr 3e-4 --recon-only --batch-size 64) ;; esac
    PYTHONPATH=$D/stage404:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage404/whole404.py" train "$A/stage353/s353_tune" "$W/unbroken_${x}_j1p5_" cold 100 50 "${FLAGS[@]}" "${more[@]}" > "$W/unbroken_$x.log" 2>&1
done
"$PY" "$C/stage424/check_mock424.py" "$O" "$A" "$W"
