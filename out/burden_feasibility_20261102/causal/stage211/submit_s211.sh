#!/bin/bash
# Stage 211 (rules in causal/stage211/NOTES.md): one Run:ai GPU job (any type), burden-s211, submitted only with the
# user's OK. Read-only checks first: test_score211.py passed on stand-ins; stage 156's aggregate score.json is the PC's
# and holds no subject ID; the 2 mm bank, stage 156's work folder (with its parcels) and the inputs that rebuild its
# subjects exist on the cluster; stage 156's modules there equal the PC's (region_adni.py: the cluster's recorded copy,
# as stages 179, 190, 198 and 199); stage 179's score179.py there is the PC's; no burden-s211 job and no result exist.
# Then it copies into stage211/ (checksums checked): score211.py, the 3DINO adapter (models/three_dino.py, as
# three_dino.py), stage 156's score.json, the job script, 3DINO's upstream model code (its dinov2 package) and the
# exported backbone (model.pt, config.json, parity211.json); submits; and starts wait_s211.sh. No ADNI data moves.
# The job log is appended to, never overwritten.
# DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage211
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
UPSTREAM=$HOME/projects/3DINO
BACKBONE=/data/natalia/dino/stage211_backbone
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
grep -q "TEST SCORE211 PASSES" "$S/test_score211.log" 2> /dev/null || { echo "test_score211.py has not passed"; exit 1; }
cmp -s "$D/causal/stage199/stage156_score.json" "$D/causal/stage156/score.json" \
    || { echo "stage199/stage156_score.json is not stage 156's"; exit 1; }
! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$D/causal/stage156/score.json" || { echo "stage 156's score.json holds a subject ID"; exit 1; }
[ "$(sha256sum "$BACKBONE/model.pt" | cut -c1-64)" = "$(python3 -c "import json; print(json.load(open('$BACKBONE/parity211.json'))['model_sha256'])")" ] \
    || { echo "the exported backbone does not match its parity file"; exit 1; }
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage156/work/parcels.npz stage105/anchors.csv"
need="$need stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for split in train val test; do
    for k in t1 t1_res flair ids; do need="$need bank_n4_96/${split}_$k.npy"; done
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score211.py does not call (stages 179, 190, 198 and 199's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
[ "$(remote "sha256sum $R/stage179/score179.py" | cut -c1-64)" = "$(sha256sum $D/causal/stage179/score179.py | cut -c1-64)" ] \
    || { echo "stage179/score179.py differs between the machines"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qw "burden-s211" <<< "$jobs" || { echo "a burden-s211 job already exists"; exit 1; }
! remote "test -e $A/stage211/score.json" || { echo "adni/stage211/score.json already exists"; exit 1; }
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
run remote "mkdir -p $R/stage211/backbone $R/stage211/3DINO"
copy "$S/score211.py" stage211/score211.py
copy models/three_dino.py stage211/three_dino.py
copy "$D/causal/stage156/score.json" stage211/stage156_score.json
copy "$S/job_s211.sh" stage211/job_s211.sh
for f in config.json parity211.json model.pt; do copy "$BACKBONE/$f" "stage211/backbone/$f"; done
if [ "${DRY:-0}" = 1 ]; then
    echo "+ tar dinov2 (no __pycache__) from $UPSTREAM to $HOST:$R/stage211/3DINO"
else
    tar -C "$UPSTREAM" --exclude=__pycache__ -cf - dinov2 | remote "tar -C $R/stage211/3DINO -xf -"
    for f in dinov2/models/vision_transformer.py dinov2/layers/patch_embed3d.py dinov2/models/__init__.py; do
        [ "$(remote "sha256sum $R/stage211/3DINO/$f" | cut -c1-64)" = "$(sha256sum "$UPSTREAM/$f" | cut -c1-64)" ] \
            || { echo "3DINO's $f differs after the copy"; exit 1; }
    done
    echo "copied 3DINO's dinov2 package ($(git -C "$UPSTREAM" rev-parse --short=12 HEAD))"
fi
cmd="cd $REPO && bash $D/stage211/job_s211.sh >> $D/logs/stage211.log 2>&1"
run remote "runai training standard submit burden-s211 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s211 (log $D/logs/stage211.log)"
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s211.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s211.sh started (PID in $S/run/wait.pid)"
fi
