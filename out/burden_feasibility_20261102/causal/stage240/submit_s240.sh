#!/bin/bash
# Stage 240's job (rules in causal/stage240/NOTES.md, with correction 1): one CPU-only Run:ai job, burden-s240,
# submitted only with the user's OK. Read-only checks first:
#   - the tests pass on the PC;
#   - the copied modules are the unchanged copies (stage 188's memorisation.py, stage 189's batches.py, stage 219's
#     seed_stability.py), and the margins in score240.py are the simulation's (sim/margins.json);
#   - every other module of the study's folders that the scorer loads on the PC (stage 187's readout, the root's
#     panel_check.py and residual.py and what they import, the lpips shim) is byte-identical on the cluster, and no
#     file earlier on the job's PYTHONPATH shadows it or the repository's packages;
#   - C's, CV's and the 64-unit exports, the bank, the anchors, FreeSurfer's table and the manifest exist;
#   - no burden-s240 job and no stage 240 result exist; Run:ai is logged in.
# Then it copies score240.py, core240.py, memorisation.py, batches.py, seed_stability.py and job_s240.sh into the
# checkout's stage240/ (checksums checked), submits, and starts wait_s240.sh. No ADNI data moves.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage240/submit_s240.sh       # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage240
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s240
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
COPIED="score240.py core240.py memorisation.py batches.py seed_stability.py job_s240.sh"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }

ROOT=$(pwd)
export PYTHONPATH=$ROOT/$S:$ROOT/$D/causal/stage187:$ROOT/$D:$ROOT/out/regional_pilot_20261028/shim:$ROOT  # the job's path
(cd "$S" && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_core240 test_score240 > test_s240.log 2>&1) \
    || { echo "the tests fail (see $S/test_s240.log)"; exit 1; }
echo "the tests pass on the PC"
for pair in memorisation.py:ae0cecd5ed06 batches.py:101e156ede24 seed_stability.py:daf32adad324; do
    f=${pair%%:*}
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "${pair##*:}" ] || { echo "$f is not the unchanged copy"; exit 1; }
done
echo "the copied modules are unchanged (stage 188's memorisation.py, stage 189's batches.py, stage 219's seed_stability.py)"
"$PY" -c "import json, score240 as S
m = json.load(open('$S/sim/margins.json'))['margins']
assert S.margins_from(m) == S.MARGINS, (S.margins_from(m), S.MARGINS)
print('the margins in score240.py are the simulation\'s:', S.MARGINS)" || { echo "the margins differ"; exit 1; }
# One remote script. Each study module the scorer loads on the PC (other than stage240's, copied below) is found on
# the cluster the way the job's PYTHONPATH finds it ($D/stage240, $D/stage187, $D/stage90, $D, the shim) and must be
# byte-identical to the PC's: the cluster keeps panel_check.py (K′'s LooKernel), chart_check.py and pool_check.py in
# stage90/, the PC at the study root. Two modules are exempt, because they are imported but never run on the scorer's
# path: bank.py (chart_check's and pool_check's simulated bank) and warm.py (adni_anchors.floor's encoder, for
# untrained floors, which this stage does not compute); a difference there is printed, not refused. The repository's
# packages must not be shadowed by a file of the study.
check=$(PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 "$PY" - "$D" <<'EOF'
import hashlib, os, sys
import score240, core240, memorisation, batches, seed_stability, adni_anchors, own_parts, shared_measures  # noqa
import code_to_code, recross, width, panel_check, residual  # noqa
d = sys.argv[1]
order = " ".join(f"$REPO/{x}" for x in (f"{d}/stage240", f"{d}/stage187", f"{d}/stage90", d,
                                         "out/regional_pilot_20261028/shim"))
exempt = {"bank", "warm"}
lines, n = [], 0
for name, (rel, _) in sorted(score240.study_modules().items()):
    if rel.startswith(f"{d}/causal/stage240/"):
        continue
    top = name.split(".")[0]
    tail = f"{top}/__init__.py" if rel.endswith("/__init__.py") else f"{top}.py"
    sha = hashlib.sha256(open(rel, "rb").read()).hexdigest()
    say = "note: differs (off the scorer's path)" if top in exempt else "differs"
    lines.append(f"f=; for x in {order}; do [ -e $x/{tail} ] && {{ f=$x/{tail}; break; }}; done; "
                 f"[ -n \"$f\" ] || echo 'missing: {top}'; "
                 f"[ -z \"$f\" ] || [ \"$(sha256sum $f | cut -c1-64)\" = {sha} ] || echo \"{say}: {top} ($f)\"")
    n += 1
for pkg in ("training", "models", "utils", "eval", "data"):
    lines.append(f"for x in {order}; do [ ! -e $x/{pkg}.py ] && [ ! -e $x/{pkg}/__init__.py ] "
                 f"|| echo \"shadowed: the repository package {pkg} in $x\"; done")
print(f"# {n} modules")
print("\n".join(lines))
EOF
) || { echo "cannot list the scorer's modules"; exit 1; }
out=$(remote "REPO=$REPO bash -s" <<< "$check")
bad=$(grep -v '^note:' <<< "$out" || true)
[ -z "$bad" ] || { echo "the cluster's modules are not the PC's:"; echo "$bad"; exit 1; }
total=$(head -1 <<< "$check" | cut -d' ' -f2)
notes=$(grep -c '^note:' <<< "$out" || true)
echo "the cluster resolves $((total - notes)) of the $total study modules the scorer loads to the PC's copies; $notes exempt:"
grep '^note:' <<< "$out" || true
P1=adni_n4_96_codebatch_predict1_c20_20k
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv bank_n4_96/train_flair.npy"
need="$need bank_n4_96/basis_t1.npz bank_n4_96/basis_flair.npz"
for s in 42 1 2; do
    need="$need stage131/exports/${P1}_j3_s$s.npz stage220/exports/${P1}_j3_v100_s$s.npz"
    need="$need stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s$s.npz"
done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
echo "all $(wc -w <<< "$need") inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login|unauthori' <<< "$jobs"; then
    echo "runai is not logged in"; exit 1
fi
! grep -qw "$JOB" <<< "$jobs" || { echo "a $JOB job already exists"; exit 1; }
! remote "test -e $A/stage240/score.json" || { echo "adni/stage240/score.json already exists"; exit 1; }
echo "checks passed: no $JOB job and no stage 240 result on the cluster; Run:ai is logged in"
copy() {
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs"; exit 1; }
    run scp -q -o BatchMode=yes "$1" "$HOST:$R/$2"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/$2" | cut -c1-64)" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $2 (${here:0:12})"
    fi
}
run remote "mkdir -p $R/stage240 $R/logs"
for f in $COPIED; do copy "$S/$f" "stage240/$f"; done
cmd="cd $REPO && bash $D/stage240/job_s240.sh >> $D/logs/stage240.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "$(date '+%F %H:%M') submitted $JOB (log $D/logs/stage240.log)"
mkdir -p "$S/run"
setsid nohup bash "$S/wait_s240.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
echo "wait_s240.sh started (PID in $S/run/wait.pid)"
