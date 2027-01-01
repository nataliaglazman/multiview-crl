#!/bin/bash
# Stage 445: both job scripts themselves on made-up scans, in a folder laid out like the cluster's checkout.   bash mock445.sh WORK   (WORK: a new folder)
# Stage 364's six networks are trained for 100 steps by their own trainers on scans drawn by stage 355's own code; then the three new runs (one killed after a save and started again) and the scoring job.
set -uo pipefail
source "$(dirname "$0")/env445.sh"
ROOT=/home/ng24/projects/multiview-crl D=out/burden_feasibility_20261102 OLD=$HOME/s364_mock2/checkout W=${1:?} bad=0
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
[ "$(free -g | awk 'NR==2{print $7}')" -ge 8 ] || { echo "less than 8 GB of memory free"; exit 1; }
echo 600 > /proc/self/oom_score_adj
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
M=$W/checkout; mkdir -p "$W/bin" "$M/$D" "$M/out"; cp -r "$OLD/out/regional_pilot_20261028" "$M/out/"
for p in data eval models training utils; do ln -s "$ROOT/$p" "$M/$p"; done
(cd "$OLD/$D" && tar cf - --exclude=./adni .) | tar xf - -C "$M/$D"; cd "$M" || exit 1
A=$D/adni O=$D/adni/stage445 H=$D/stage445
mkdir -p "$A"/{runs,logs,stage353,stage364/exports,stage355/draw} "$H"; cp -r "$OLD/$A"/{bank_n4_96,bank_n4_192,bank_n4_64} "$A/"; echo C > "$A/stage353/CHOICE"
cp "$C"/stage445/{RULES.md,RULES_ADD.md,encode445.py,score445.py,second445.py,check445.py,job_train445.sh,job_score445.sh} "$H/"; cp "$C/stage364/banks.sha256" "$D/stage364/"
expect() { if grep -q -- "$2" <<< "$1"; then echo "ok: $(tail -n 1 <<< "$1" | cut -c1-330)"; else echo "WRONG, wanted '$2': $(tail -n 3 <<< "$1" | cut -c1-400)"; bad=1; fi; }

echo "== the code files that the jobs ask for: the cluster's versions"
$PY - "$C" "$D" <<'P' || exit 1
import hashlib, re, shutil, sys
from pathlib import Path
C, D = Path(sys.argv[1]), Path(sys.argv[2]); A = D / "adni"; sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
job, train = D / "stage445/job_score445.sh", D / "stage445/job_train445.sh"
want = re.findall(r"^check \$D/(\S+) (\w{12})$", job.read_text(), re.M) + re.findall(r"(?<= )(stage(?!445)\d+/\S+?):(\w{12})", train.read_text())
for f, s in want:
    if f.startswith(("stage445/", "stage364/banks")): continue
    for src in (D / f, C / f, C / "stage371/cluster_code" / f, C.parent / f, C / "stage371/cluster_code/stage90" / Path(f).name):
        if src.exists() and sha(src) == s:
            if src != D / f: (D / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(src, D / f)
            break
    else: raise SystemExit(f"no copy of {f} with the cluster's checksum")
print(len(want), "code files are the cluster's")
P
echo "== scans with spots, drawn by stage 355's own code"
RUNPATH=$H:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
PYTHONPATH=$RUNPATH $PY - "$A" "$D" <<'P' || exit 1
import hashlib, json, re, shutil, sys
from pathlib import Path
import numpy as np
import spots355 as P
A, D = Path(sys.argv[1]), Path(sys.argv[2]); r = np.random.default_rng(1); at = []
while len(at) < 32:
    v = r.integers(12, 82, 3)
    if all(((v - w) ** 2).sum() >= 100 for w in at): at.append(v)
spot = {"voxels": [v.tolist() for v in at], "t1": [0.2, 0.313, 0.4], "flair": [0.8, 1.041, 1.2]}
(A / "stage355/place.json").write_text(json.dumps(spot))
n, volume, own, amount = P.people_of(A); out = A / "stage355/bank_spots32x4"; out.mkdir()
for v in P.VIEWS:
    s = np.stack([P.eight(b) / 8 for b in P.balls_of(at)]).astype(np.float32)
    share = np.repeat(s[None], len(amount), 0) * (r.random((len(amount), 32, P.SIDE, P.SIDE, P.SIDE)) > 0.02)
    np.savez(A / f"stage355/draw/draw_{v}.npz", a=r.uniform(0.8, 1.2, len(amount)), b=np.zeros(len(amount)), share=share.astype(np.float32), voxels=spot["voxels"])
    x = P.Scans(A, spot, A / "stage355/draw", v, amount).planted(32, 4.0)[0]
    sizes = [len(np.load(A / f"bank_n4_96/{s}_ids.npy")) for s in P.SPLITS]
    for s, y in zip(P.SPLITS, np.split(x, np.cumsum(sizes)[:-1])):
        np.save(out / f"{s}_{v}.npy", y); shutil.copy(A / f"bank_n4_96/{s}_ids.npy", out)
(out / "bank_meta.json").write_text("{}")
P
(cd "$A/stage355" && sha256sum bank_spots32x4/*) > "$D/stage364/banks.sha256"
cat > "$W/bin/python" <<EOT
#!/bin/bash
case "\$1" in *score445.py | *second445.py) exec $PY $C/stage445/world445.py driver "\$@" ;; esac
exec $PY "\$@"
EOT
chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
export S445_STEPS=100 S445_EVERY=50 S445_SAVE=10 S445_REBUILD=20 S445_PAUSE=1 S445_LOOK=1 S445_VOLUME=-99 S445_THREADS=4 W445_USED=200 W445_HELD=60
echo "== stage 364's networks, 100 steps each"
SHIM=out/regional_pilot_20261028/shim:.
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --jitter 1.5)
for s in 1 2 3; do for k in con ae; do
    if [ $k = con ]; then t=stage301 w=stage333/whole333.py r=adni_n4_96_spots32x4_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$s x=(--code-batches 20 --code-neighbours 31)
    else t=stage353 w=stage353/whole353.py r=adni_n4_96_spots32x4_uniform_lr3e4_predict0_c512_20k_j1p5_aerecon_scanonly_s$s x=(--uniform --lr 3e-4 --recon-only); fi
    PYTHONPATH=$D/$t:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/$w" train "$A/stage355/bank_spots32x4" "$A/runs/$r" cold 100 50 "${FLAGS[@]}" "${x[@]}" --seed $s --resume-every 10 > "$A/logs/$r.log" 2>&1
    grep -qx DONE "$A/logs/$r.log" || { echo "WRONG: $r: $(tail -n 1 "$A/logs/$r.log")"; exit 1; }
    c=$W/ckpt/${k}_32x4_s${s}_step00100; mkdir -p "$c"; cp "$A/runs/$r/report.json" "$c/"; ln -s "$M/$A/runs/$r/model.pt" "$c/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$A/stage364/exports" "$c" > "$W/export.log" 2>&1 || { tail -n 2 "$W/export.log"; exit 1; }
done; done; ls "$A/stage364/exports" | wc -l
echo "== the made-up files' checksums go into the copies of the job scripts"
$PY - "$D" <<'P' || exit 1
import hashlib, re, sys
from pathlib import Path
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
job, train = D / "stage445/job_score445.sh", D / "stage445/job_train445.sh"
def made(m):
    f = A / m[1]
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); f.write_text("made-up\n")
    return f"check $A/{m[1]} {sha(f)}"
t = re.sub(r"^check \$A/(\S+) \w{12}$", made, job.read_text(), flags=re.M)
job.write_text(re.sub(r"(stage364/banks.sha256) \w{12}", rf"\1 {sha(D / 'stage364/banks.sha256')}", t))
t = re.sub(r"(stage364/banks.sha256):\w{12}", rf"\1:{sha(D / 'stage364/banks.sha256')}", train.read_text())
t = re.sub(r"PLACE=\w+ SHARES=\w+", f"PLACE={sha(A / 'stage355/place.json')} SHARES={sha(A / 'stage355/draw/draw_flair.npz')}", t); train.write_text(t)
P
job() { bash "$H/job_train445.sh" "$@" 2>&1; }; score() { bash "$H/job_score445.sh" 2>&1; }
echo "== refusals"
expect "$(job 42)" "no such seed"; expect "$(job)" "no such seed"
f=$A/stage355/bank_spots32x4/val_flair.npy; cp "$f" "$W/keep"; echo x >> "$f"; expect "$(job 1)" "the scans are not stage 364's"; cp "$W/keep" "$f"
f=$A/stage355/place.json; cp "$f" "$W/keep"; echo " " >> "$f"; expect "$(job 1)" "the places are not stage 355's"; cp "$W/keep" "$f"
expect "$(score)" "nothing is read before all three are"
echo "== the hour limit"; expect "$(S445_LIMIT=12 job 3)" "hour limit"; expect "$(S445_LIMIT=12 job 3)" "hour limit"; mv "$O/seconds_D_s3" "$W/"
echo "== two at once; one is killed after a save and started again"
RUN=$O/runs/adni_n4_96_spots32x4diff_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s1
mv "$O/bank_spots32x4diff" "$W/first_bank"
setsid bash "$H/job_train445.sh" 1 > "$W/d1.log" 2>&1 & pid=$!
job 2 > "$W/d2.log" & other=$!
for i in $(seq 6000); do [ -e "$RUN/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
pkill -9 -s $pid; wait $pid 2> /dev/null; wait $other; echo "stopped seed 1; saves: $(ls "$RUN/resume.pt" 2> /dev/null | wc -l)"
cmp "$W/first_bank/train_flair.npy" "$O/bank_spots32x4diff/train_flair.npy" && echo "ok: the scans come out the same every time" || bad=1
job 1 >> "$W/d1.log"; expect "$(cat "$W/d1.log")" "JOB DONE D_s1"; expect "$(cat "$W/d2.log")" "JOB DONE D_s2"; expect "$(grep -a "continued on" "$O/logs/$(basename "$RUN").log")" "continued on"
grep -hE "SHUFFLE|DRAWN|byte for byte|trained;" "$W/d1.log" "$W/d2.log" | cut -c1-300
expect "$(job 3)" "JOB DONE D_s3"; expect "$(job 3)" "done before this start"
echo "== a run with another setting is refused"
cp "$RUN/report.json" "$W/report.json"; mv "$O/DONE_D_s1" "$W/"; sed -i 's/"jitter": "1.5"/"jitter": "3.0"/' "$RUN/report.json"; expect "$(job 1)" "differs from stage 364's in: bank, jitter, out"; cp "$W/report.json" "$RUN/report.json"; expect "$(job 1)" "JOB DONE D_s1"
echo "== the scoring job"
f=$A/stage364/exports/con_32x4_s2_step00100.npz; cp "$f" "$W/keep.npz"; $PY -c "
import sys, numpy as np
d = dict(np.load(sys.argv[1])); d['code_test'] = d['code_test'] + 0.01; np.savez(sys.argv[1], **d)" "$f"; expect "$(score)" "a network does not give its saved codes"; cp "$W/keep.npz" "$f"
expect "$(S445_VOLUME=99 score)" "a check fails; no result is written"; grep -q "VERDICT\|kept" "$O/out/result.txt" && { echo "WRONG: a result is written"; bad=1; }; tail -n 1 "$O/out/result.txt"
expect "$(S445_LAST=0 score)" "JOB DONE score"; grep -c MISSING "$O/out/result.txt"; mv "$O/DONE_score" "$W/"
time score > "$W/score.log"; expect "$(cat "$W/score.log")" "JOB DONE score"; cat "$W/score.log" | cut -c1-260; cat "$O/out/result.txt"; expect "$(score)" "done before this start"
grep -q MISSING "$O/out/result.txt" && bad=1
[ $bad = 0 ] && echo "MOCK 445 PASSES" || echo "MOCK 445 FAILS"
