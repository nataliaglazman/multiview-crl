#!/bin/bash
# Stage 260 submission (rules in causal/stage260/NOTES.md, written 18 Dec before any result).
#   bash .../submit_s260.sh s    part S: one CPU job (burden-s260-s), exports only. The user's "also run the seed
#                                comparison" (18 Dec) covers this one.
#   bash .../submit_s260.sh x    part X: one CPU job (burden-s260-x), exports only. The user's "can we also run the
#                                comparative test between the two seed comparisons?" (18 Dec) covers this one.
#   bash .../submit_s260.sh l    parts L and W: one V100 job (burden-s260-l, the layers); its watcher then submits
#                                one CPU job (burden-s260-l-score). Needs the user's OK (amendment A2: one OK, both).
#   DRY=1 bash .../submit_s260.sh x                                 # checks only, prints what it would do
# Part S was submitted (12:05) without node exclusions; parts X and L exclude h1-h3 (the user's rule since stage 246).
# Checks everything first, copies the job script and scorer into the checkout's stage260/ (checksums checked), submits,
# and starts the part's watcher, which copies the aggregates back and reads the rules. Stage 251's submit_s251.sh,
# adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PART=${1:?part: s, x or l}
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage260
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
HNODES="--exclude-node h1 --exclude-node h2 --exclude-node h3"
for n in h1 h2 h3; do grep -q -- "--exclude-node $n" <<< "$HNODES" || { echo "the exclusions lack $n"; exit 1; }; done
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
case "$PART" in
s)
    (cd "$S" && PYTHONPATH=.:../stage222:. OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore "$PY" -m unittest -q \
        test_seeds260.py > /dev/null 2>&1) || { echo "test_seeds260.py fails"; exit 1; }
    echo "the tests pass on the PC"
    [ "$(sha256sum $D/causal/stage222/seed_stability.py | cut -c1-12)" = daf32adad324 ] || { echo "the PC's seed_stability.py changed"; exit 1; }
    [ "$(sha256sum $D/causal/stage222/memorisation.py | cut -c1-12)" = ae0cecd5ed06 ] || { echo "the PC's memorisation.py changed"; exit 1; }
    same "$D/causal/stage222/seed_stability.py" "$R/stage222/seed_stability.py"
    same "$D/causal/stage222/memorisation.py" "$R/stage222/memorisation.py"
    remote "test ! -e $R/stage260/seed_stability.py && test ! -e $R/stage260/memorisation.py" \
        || { echo "a measure copy sits in stage260/: it would be imported in place of stage 222's"; exit 1; }
    echo "the cluster's measures are stage 222's copies"
    need=""
    for s in 42 1 2; do
        need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.npz"
        need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aerecon_s$s.npz"
        need="$need stage150/c512/exports/adni_n4_96_codebatch_predict1_c512_20k_j3_s$s.npz"
        need="$need stage175/ae96_u512_s$s/trained.npz"
        need="$need stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s$s.npz"
        need="$need stage175/ae96_u64_s$s/trained.npz"
        need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    done
    missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
    [ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
    remote "test ! -e $R/adni/stage260/seeds.json && test ! -e $R/adni/logs/stage260_s.log" \
        || { echo "part S has already run (adni/stage260/seeds.json or its log exists)"; exit 1; }
    if grep -qE "burden-s260-s( |$)" <<< "$jobs"; then echo "burden-s260-s already exists"; exit 1; fi
    echo "inputs are on the cluster; part S has not run; checks passed"
    run remote "mkdir -p $R/stage260 $R/adni/stage260 $R/adni/logs"
    for f in job_s260_s.sh seeds260.py; do
        run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage260/$f"
        if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage260/$f"; fi
    done
    cmd="cd $REPO && bash $D/stage260/job_s260_s.sh > $D/adni/logs/stage260_s.log 2>&1"
    run remote "runai training standard submit burden-s260-s --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    if [ "${DRY:-0}" != 1 ]; then
        nohup bash "$S/wait_s260_s.sh" > "$S/wait_s.log" 2>&1 &
        echo $! > "$S/wait_s.pid"
        echo "submitted burden-s260-s; wait_s260_s.sh (PID $(cat "$S/wait_s.pid")) is watching (log $S/wait_s.log)"
    fi
    ;;
x)
    (cd "$S" && PYTHONPATH=.:../stage222:. OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore "$PY" -m unittest -q \
        test_matched260.py test_seeds260.py > /dev/null 2>&1) || { echo "test_matched260.py or test_seeds260.py fails"; exit 1; }
    echo "the tests pass on the PC"
    [ "$(sha256sum $D/causal/stage222/seed_stability.py | cut -c1-12)" = daf32adad324 ] || { echo "the PC's seed_stability.py changed"; exit 1; }
    [ "$(sha256sum $D/causal/stage222/memorisation.py | cut -c1-12)" = ae0cecd5ed06 ] || { echo "the PC's memorisation.py changed"; exit 1; }
    same "$D/causal/stage222/seed_stability.py" "$R/stage222/seed_stability.py"
    same "$D/causal/stage222/memorisation.py" "$R/stage222/memorisation.py"
    remote "test ! -e $R/stage260/seed_stability.py && test ! -e $R/stage260/memorisation.py" \
        || { echo "a measure copy sits in stage260/: it would be imported in place of stage 222's"; exit 1; }
    echo "the cluster's measures are stage 222's copies"
    need=""
    for s in 42 1 2; do
        need="$need stage222/exports/adni_n4_96_codebatch_predict0_c20_20k_j3_aeenc_s$s.npz"
        need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.npz"
        need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
        need="$need stage150/c512/exports/adni_n4_96_codebatch_predict1_c512_20k_j3_s$s.npz"
        need="$need stage157/ae96_u20_s$s/trained.npz"
        need="$need stage175/ae96_u512_s$s/trained.npz"
        need="$need stage220/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s.npz"
    done
    missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
    [ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
    remote "test ! -e $R/adni/stage260/matched.json && test ! -e $R/adni/logs/stage260_x.log" \
        || { echo "part X has already run (adni/stage260/matched.json or its log exists)"; exit 1; }
    if grep -qE "burden-s260-x( |$)" <<< "$jobs"; then echo "burden-s260-x already exists"; exit 1; fi
    echo "inputs are on the cluster; part X has not run; checks passed"
    run remote "mkdir -p $R/stage260 $R/adni/stage260 $R/adni/logs"
    for f in job_s260_x.sh matched260.py seeds260.py; do
        run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage260/$f"
        if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage260/$f"; fi
    done
    cmd="cd $REPO && bash $D/stage260/job_s260_x.sh > $D/adni/logs/stage260_x.log 2>&1"
    run remote "runai training standard submit burden-s260-x --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $HNODES \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    if [ "${DRY:-0}" != 1 ]; then
        nohup bash "$S/wait_s260_x.sh" > "$S/wait_x.log" 2>&1 &
        echo $! > "$S/wait_x.pid"
        echo "submitted burden-s260-x; wait_s260_x.sh (PID $(cat "$S/wait_x.pid")) is watching (log $S/wait_x.log)"
    fi
    ;;
l)
    EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d $HNODES"
    for n in dgxa100-a dgxa100-b dgxa100-c dgxa100-d; do
        grep -q -- "--exclude-node $n" <<< "$EXCLUDE" || { echo "the exclusions lack $n"; exit 1; }
    done
    PYTHONPATH=$S:$D/causal/stage251:$D/causal/stage187:$D/causal/stage90:$D:out/regional_pilot_20261028/shim:. \
        OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore "$PY" -m unittest -q "$S/test_score260.py" > /dev/null 2>&1 \
        || { echo "test_score260.py fails"; exit 1; }
    echo "the tests pass on the PC"
    lay=$(sha256sum "$S/layers260.py" | cut -c1-12)
    grep -q "^layers260.py $lay$" "$S/check_layers260.txt" && grep -q "^CHECK LAYERS PASSES" "$S/check_layers260.txt" \
        || { echo "check_layers260.txt does not pass for this layers260.py ($lay)"; exit 1; }
    grep -q "^layers260.py $lay; warm (cluster root) 69506dc92387" "$S/check_layers260_cw.txt" \
        && grep -q "^CHECK LAYERS (CLUSTER WARM) PASSES" "$S/check_layers260_cw.txt" \
        || { echo "check_layers260_cw.txt does not pass for this layers260.py ($lay)"; exit 1; }
    echo "the layer checks pass (the PC's and the cluster's root warm.py)"
    there=$(remote "sha256sum $R/warm.py" | cut -c1-12)
    [ "$there" = 69506dc92387 ] || { echo "the cluster's root warm.py is $there, not the checked 69506dc92387"; exit 1; }
    # PC path (under the study folder) : cluster path (the checkout has no causal/ level; panel_check and pool_check
    # sit in its stage90/)
    for pair in causal/stage228/warm.py:stage228/warm.py causal/stage228/export228.py:stage228/export228.py \
        code_audit.py:code_audit.py panel_check.py:stage90/panel_check.py pool_check.py:stage90/pool_check.py \
        causal/stage251/score251.py:stage251/score251.py causal/stage187/retrain.py:stage187/retrain.py \
        causal/stage187/recross.py:stage187/recross.py causal/stage187/width.py:stage187/width.py \
        causal/stage187/adni_anchors.py:stage187/adni_anchors.py causal/stage187/own_parts.py:stage187/own_parts.py \
        causal/stage187/shared_measures.py:stage187/shared_measures.py \
        causal/stage187/code_to_code.py:stage187/code_to_code.py; do
        same "$D/${pair%%:*}" "$R/${pair#*:}"
    done
    echo "the cluster's code is the PC's (and its root warm.py the checked one)"
    shadow=$(remote "cd $R/stage260 && ls warm.py code_audit.py export228.py score251.py retrain.py recross.py width.py \
        adni_anchors.py own_parts.py shared_measures.py code_to_code.py panel_check.py pool_check.py 2> /dev/null || true")
    shadow="$shadow$(remote "cd $R && ls stage251/panel_check.py stage251/pool_check.py stage187/panel_check.py stage187/pool_check.py \
        2> /dev/null || true")"
    [ -z "$shadow" ] || { echo "stage260/ holds a copy that would be imported in place of the real one: $shadow"; exit 1; }
    need="bank_n4_96/train_ids.npy stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
    for s in 42 1 2; do
        for run in adni_n4_96_codebatch_predict1_c512_20k_j3_s$s adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s; do
            need="$need runs/$run/report.json runs/$run/model.pt"
        done
        need="$need stage150/c512/exports/adni_n4_96_codebatch_predict1_c512_20k_j3_s$s.npz"
        need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s.npz"
        need="$need stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aerecon_s$s.npz"
        need="$need stage175/ae96_u512_s$s/trained.npz"
    done
    missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
    [ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
    remote "test ! -e $R/adni/stage260/layers && test ! -e $R/adni/stage260/score_l.json \
        && test ! -e $R/adni/logs/stage260_l.log && test ! -e $R/adni/logs/stage260_l_score.log" \
        || { echo "part L has already run (adni/stage260/layers, score_l.json or a log exists)"; exit 1; }
    for job in burden-s260-l burden-s260-l-score; do
        if grep -qE "$job( |$)" <<< "$jobs"; then echo "$job already exists"; exit 1; fi
    done
    echo "inputs are on the cluster; part L has not run; checks passed"
    run remote "mkdir -p $R/stage260 $R/adni/stage260 $R/adni/logs"
    for f in job_s260_l.sh job_s260_l_score.sh layers260.py score260.py; do
        run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage260/$f"
        if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage260/$f"; fi
    done
    cmd="cd $REPO && bash $D/stage260/job_s260_l.sh > $D/adni/logs/stage260_l.log 2>&1"
    run remote "runai training standard submit burden-s260-l --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    if [ "${DRY:-0}" != 1 ]; then
        nohup bash "$S/wait_s260_l.sh" > "$S/wait_l.log" 2>&1 &
        echo $! > "$S/wait_l.pid"
        echo "submitted burden-s260-l; wait_s260_l.sh (PID $(cat "$S/wait_l.pid")) is watching and submits"
        echo "burden-s260-l-score when the layers are done (log $S/wait_l.log)"
    fi
    ;;
*)
    echo "part must be s, x or l"; exit 1 ;;
esac
