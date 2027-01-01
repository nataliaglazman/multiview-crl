#!/bin/bash
# Stage 466: the job itself on made-up people, from stage 457's trial457.sh. Each world gets a new folder; nothing is deleted but single files of the rehearsal.   bash trial466.sh NEW_FOLDER WORLD   (SPOIL=1: also the planted faults)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=${1:?} world=${2:?} D=out/burden_feasibility_20261102 FROM=/data/natalia/stage416_trial/r/checkout J=${J:-6}
[ ! -e "$W" ] || [ -n "${RESUME:-}" ] || { echo "$W exists"; exit 1; }  # RESUME=1: the world and its finished pieces are there
export PY=/home/ng24/miniconda3/envs/monai_env/bin/python PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 S425_STUDIES=${K:-4}
echo 600 > /proc/self/oom_score_adj
mkdir -p "$W/checkout/$D/adni" "$W/bin"; W=$(cd "$W" && pwd); cd "$W/checkout" || exit 1
for f in "$FROM"/*; do [ "$(basename "$f")" = out ] || ln -sfn "$f" .; done
for f in "$FROM"/out/*; do [ "$(basename "$f")" = burden_feasibility_20261102 ] || ln -sfn "$f" out/; done
for f in "$FROM/$D"/*; do case "$(basename "$f")" in adni|stage4*) ;; *) ln -sfn "$f" "$D/" ;; esac; done
for f in bank_n4_64 stage105 stage115 stage138; do ln -sfn "$FROM/$D/adni/$f" "$D/adni/"; done
for s in 400 406 425 460; do ln -sfn "$HERE/../stage$s" "$D/stage$s"; done
mkdir -p "$D/stage431c" "$D/stage466"
cp "$HERE/../stage431/third/score431.py" "$D/stage431c/"
export A=$W/checkout/$D/adni H=$W/checkout/$D/stage466
O=$A/stage466 NAMES=$HERE/names.txt; away=0
again() { (cd "$A" && xargs sha256sum < "$NAMES") > "$H/inputs.sha256"; }
anew() { away=$((away + 1)); mv "$O" "$W/away$away"; }  # the finished pieces out of the way
P=$(A=$D/adni H=$D/stage466; eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$HERE/job466.sh")")
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
job() { SECONDS=0; PATH=$W/bin:$PATH bash "$H/${WHICH:-job466.sh}" | cut -c1-900; echo "$SECONDS s"; }
cp "$HERE"/{RULES.md,read466.py,again466.py,world466.py,job466.sh} "$H/"
echo "== WORLD $world $(date +%T)"; [ -n "${RESUME:-}" ] || PYTHONPATH=$P $PY "$H/world466.py" "$A" "$world" || exit 1
(cd "$H" && sha256sum RULES.md read466.py again466.py > files.sha256); again
$PY - "$H/job466.sh" "$D" "$J" <<'END'
import hashlib, re, sys
from pathlib import Path
job, D, J = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
def one(m):
    f = Path(m[1].replace("$A", D + "/adni").replace("$D", D)); now = hashlib.sha256(f.read_bytes()).hexdigest()[:12] if f.exists() else "missing"
    if now != m[2]: print("made-up or changed for the rehearsal:", f)
    return f"check {m[1]} {now}" if f.exists() else ""
s = re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M)
s = re.sub(r"^\[ (-z \"\$\{S425|! -e \"\$A/stage466_world).*\n", "", s, flags=re.M)
half = max(J // 2, 1)
s = re.sub(r"(step (?:prepare|arms|mix) --jobs) \d+", rf"\g<1> {J}", s).replace("step bias --jobs 14", f"step bias --jobs {half}").replace("step rest --jobs 10", f"step rest --jobs {half}").replace('"$O" "$A" 14', f'"$O" "$A" {J}')
job.write_text(s)
at = 'clean "$O/early.txt"\n'
assert s.count(at) == 1
job.with_name("short466.sh").write_text(s.replace(at, at + 'echo "$(date "+%F %T") SHORT: stops after rules 1, 2 and 4"; exit 0\n'))
END
[ -z "${QUICK:-}" ] || { WHICH=short466.sh job; sed -n '2,9p' "$O/early.txt" | cut -c1-260; echo "TRIAL 466 $world END"; exit 0; }  # only what is new: the shares with rules 1, 2 and 4
job; sed -n '2,14p;/^mean shares/,/^amigo/p' "$O/rule.txt" | cut -c1-260
[ -n "${SPOIL:-}" ] || { echo "TRIAL 466 $world END"; exit 0; }
bad() { # WHAT FILE CODE: the fault, then the job again on the finished pieces
    echo "== $1"; cp "$A/$2" "$W/keep"; $PY -c "import numpy as np, sys; f = sys.argv[1]; $3" "$A/$2"; again; rm -f "${O:?}/result.json" "${O:?}/rule.txt" "${O:?}/early.txt"; job | tail -n 2 | cut -c1-900; ls "$O/early.txt" "$O/rule.txt" 2>&1 | grep -o "[a-z]*.txt'*: No such.*\|[a-z]*.txt$"; cp "$W/keep" "$A/$2"; }
WHICH=short466.sh bad "gate 2, a reading of stage 454" "stage454/parts/all_R1_0_T1.npy" "x = np.load(f); x[3, 3] += .01; np.save(f, x)"
WHICH=short466.sh bad "gate 2, stage 457's autoencoder" "stage457/parts/all_E+b2_0_side.npy" "x = np.load(f); x[3, 3] += .01; np.save(f, x)"
bad "gate 5, a bias of stage 454" "stage454/bias/R42+n42_0_side.npz" "d = dict(np.load(f)); d['usual'][0, 0] += .01; np.savez(f, **d)"
WHICH=short466.sh bad "gates 3 and 6, shares' predictions off in one fold" "stage466/mix/Best1_side_0.npz" "d = dict(np.load(f)); d['said'] = d['said'] * .5; np.savez(f, **d)"
WHICH=short466.sh bad "gate 7, stage 460's W: only rule 4 is lost" "stage460/parts/n1.npz" "d = dict(np.load(f)); d['all'] += .01; np.savez(f, **d)"
bad "the last bad file put back: all well again" "stage460/parts/n1.npz" "pass"; grep "^RULE" "$O/rule.txt"; cut -c1-300 "$O/early.txt"
echo "== the checksums: one number of a code changed"; f=$A/$(grep 'F64_g05_.*step20000' "$NAMES"); cp "$f" "$W/keep"; $PY -c "import numpy as np, sys; d = dict(np.load(sys.argv[1])); d['code_test'][0, 0, 0] += 1; np.savez(sys.argv[1], **d)" "$f"; job | tail -n 2; cp "$W/keep" "$f"
all64() { # WHAT CODE: a fault in all 64 small parcels
    echo "== $1"; mkdir -p "$W/all"; cp "$A"/stage330/exports/*F64_g*step20000.npz "$W/all/"
    $PY -c "import glob, numpy as np, sys
for f in glob.glob(sys.argv[1] + '/stage330/exports/*F64_g*step20000.npz'):
    d = dict(np.load(f))
    $2
    np.savez(f, **d)" "$A"; again; anew; job | tail -n 2 | cut -c1-300; cp "$W"/all/*.npz "$A/stage330/exports/"; }
all64 "one size with its people exchanged" "d |= {k: d[k][:, ::-1] for k in ('code_train', 'code_val', 'code_test')}"
all64 "one size from the wrong scan" "d |= {k: d[k][::-1] for k in ('code_train', 'code_val', 'code_test')}"
all64 "one size in another order of people" "d['ids_val'] = d['ids_val'][::-1]"
echo "== a copy counted twice"; w=$A/stage421/exports; one=$(ls "$w"/*_s1_step20000.npz); cp "$one" "$W/keep"; cp "$(ls "$w"/*_s42_step20000.npz)" "$one"; again; anew; job | tail -n 2 | cut -c1-300; cp "$W/keep" "$one"
echo "== a setting of the tests in the real job"; mkdir -p "$W/x/y/z"; cp "$HERE/job466.sh" "$W/x/y/z/"; bash "$W/x/y/z/job466.sh" | tail -n 1
echo "TRIAL 466 $world END"
