#!/bin/bash
# Stage 263's job (rules in causal/stage263/NOTES.md): one CPU-only Run:ai job, burden-s263, submitted only with the
# user's OK. Read-only checks first: test_score263.py passed end to end; the noise check finished and score263.py's
# "adds" line gives at most 5% false "adds" in its world E (the null); stage 218's 160,000-step exports, stage 251's six exports (E512 and its untrained
# twin), the 2 mm bank's ids, stage 156's work folder and the inputs that rebuild its subjects exist; the results of
# stage 225 A1, stage 232 and stage 237 on the cluster equal the PC's copies (gates G1 and G2 compare against them); the
# cluster's score237.py, score232.py, score225.py, score225_a1.py, score226.py and seed_stability.py equal the PC's;
# stage 115's causal-learn wheels exist; stage 221's scorer and width code there are the PC's; stage 156's modules and
# stage 179's scorer are the PC's; no burden-s263 job and no result exist. Then it copies score263.py and job_s263.sh
# into stage263/ (checksums checked), submits (16 cores; not on h1-h3, the user's rule), and starts wait_s263.sh. No
# ADNI data moves.
# DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage263
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc
EXCLUDE="--exclude-node h1 --exclude-node h2 --exclude-node h3"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -qx "TEST SCORE263 PASSES" "$S/test_score263.log" 2> /dev/null || { echo "test_score263.py has not passed end to end"; exit 1; }
$PY -c "import json, sys; sys.path.insert(0, '$S'); import score263 as G
r = json.load(open('$S/noise263.json'))
assert 'change' in r, 'the noise check has not finished'
e = [x for x in r['rows'] if x['world'] == 'E']
rate = sum(G.verdict(x['deltas']) == 'training adds links' for x in e) / len(e)
assert len(e) == 100 and rate <= 0.05, ('world E', len(e), 'replicates, false adds at the line', G.ADDS, rate)" \
    || { echo "the noise check is unfinished, or score263.py's line gives over 5% false adds in its world E"; exit 1; }
for n in h1 h2 h3; do grep -q -- "--exclude-node $n" <<< "$EXCLUDE" || { echo "the exclusions lack $n"; exit 1; }; done
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage105/anchors.csv stage225/score_cov40.json stage232/score.json"
need="$need stage237/score.json stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for s in 42 1 2; do
    need="$need stage218/exports/s${s}_160k.npz stage251/exports/${RUN}_s$s.npz"
    need="$need stage251/exports_untrained/${RUN}_s${s}_untrained.npz"
done
for split in train val test; do
    need="$need bank_n4_96/${split}_ids.npy"
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
same "$A/stage225/score_cov40.json" "$D/causal/stage225/run_a1/score_cov40.json" || { echo "A1's score_cov40.json differs"; exit 1; }
same "$A/stage232/score.json" "$D/causal/stage232/run/score.json" || { echo "stage 232's score.json differs"; exit 1; }
same "$A/stage237/score.json" "$D/causal/stage237/run/score.json" || { echo "stage 237's score.json differs"; exit 1; }
same "$R/stage237/score237.py" "$D/causal/stage237/score237.py" || { echo "stage237/score237.py differs"; exit 1; }
same "$R/stage232/score232.py" "$D/causal/stage232/score232.py" || { echo "stage232/score232.py differs"; exit 1; }
same "$R/stage225/score225.py" "$D/causal/stage225/score225.py" || { echo "stage225/score225.py differs"; exit 1; }
same "$R/stage225/score225_a1.py" "$D/causal/stage225/score225_a1.py" || { echo "stage225/score225_a1.py differs"; exit 1; }
same "$R/stage226/score226.py" "$D/causal/stage226/score226.py" || { echo "stage226/score226.py differs"; exit 1; }
same "$R/stage222/seed_stability.py" "$D/causal/stage222/seed_stability.py" || { echo "stage222/seed_stability.py differs"; exit 1; }
same "$R/stage156/crops_anat.npz" "$D/causal/stage156/crops_anat.npz" || { echo "stage156/crops_anat.npz differs"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score263.py does not call (as stages 179-237)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
same "$R/stage179/score179.py" "$D/causal/stage179/score179.py" || { echo "stage179/score179.py differs"; exit 1; }
for m in adni_width chart_check pool_check holds own_directions compress_code code_audit warm batch_price bank; do
    same "$R/stage221/$m.py" "$D/$m.py" || { echo "stage221/$m.py differs from the PC's $D/$m.py"; exit 1; }
done
same "$R/stage221/score221.py" "$D/causal/stage221/score221.py" || { echo "stage221/score221.py differs"; exit 1; }
remote "ls $R/stage115/wheels/*.whl > /dev/null" || { echo "stage 115's wheels are missing"; exit 1; }
remote "test -f $REPO/out/regional_pilot_20261028/shim/lpips/__init__.py" || { echo "the lpips shim is missing"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qw "burden-s263" <<< "$jobs" || { echo "a burden-s263 job already exists"; exit 1; }
! remote "test -e $A/stage263/score.json" || { echo "adni/stage263/score.json already exists"; exit 1; }
echo "checks passed"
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
run remote "mkdir -p $R/stage263"
for f in score263.py job_s263.sh; do copy "$S/$f" "stage263/$f"; done
cmd="cd $REPO && bash $D/stage263/job_s263.sh >> $D/logs/stage263.log 2>&1"
run remote "runai training standard submit burden-s263 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE --cpu-core-request 16 \
    --cpu-core-limit 16 --cpu-memory-request 32G --cpu-memory-limit 64G --host-path path=/nfs,mount=/nfs,readwrite \
    --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s263 (log $D/logs/stage263.log)"
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s263.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s263.sh started (PID in $S/run/wait.pid)"
fi
