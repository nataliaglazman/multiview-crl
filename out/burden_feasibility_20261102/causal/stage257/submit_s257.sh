#!/bin/bash
# Submits one of stage 257's three Run:ai jobs (rules in causal/stage257/NOTES.md), only with the user's OK:
#   bash submit_s257.sh a     burden-s257-a    CPU, 32 cores: V1 to V5
#   bash submit_s257.sh net   burden-s257-net  one GPU, 8 cores: the networks' components, saved on the cluster
#   bash submit_s257.sh b     burden-s257-b    CPU, 32 cores: V6; refused until the network job's log says DONE
# Read-only checks first, every problem listed before it stops:
#   here     all five parts of test_score257.py passed on this very code; NOTES.md holds the build section;
#   cluster  the four published reports, the box map and every module the job imports are the PC's (region_adni.py: the
#            cluster's recorded copy, as for stages 190 to 254); every input exists; no job, log or result of that part.
# Then it copies the code into stage257/ (checksums checked), submits and starts wait_s257.sh for that part. No ADNI data
# moves. DRY=1: checks only.
set -euo pipefail
PART=${1:?a, net or b}
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage257
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=burden-s257-$PART
LOG=stage257-$PART.log
CODE="core257.py score257.py nets257.py job_s257.sh"
case "$PART" in
a) made="score_codes.json score_fine.json rules_a.txt"; res="--cpu-core-request 32 --cpu-core-limit 32" ;;
net) made="components"; res="--gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16" ;;
b) made="score_nets.json rules_b.txt"; res="--cpu-core-request 32 --cpu-core-limit 32" ;;
*) echo "no part $PART"; exit 1 ;;
esac
problems=0
bad() { echo "NOT READY: $1"; problems=$((problems + 1)); }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
sha() { sha256sum "$1" 2> /dev/null | cut -c1-64; }

# here
code=$(for f in core257.py score257.py nets257.py; do printf "%s %s, " "$f" "$(sha "$S/$f" | cut -c1-12)"; done)
for part in basics worlds codes fine nets; do
    grep -q "TEST257 $part PASSES with ${code%, }" "$S/test_$part.log" 2> /dev/null \
        || bad "test_score257.py's $part part has not passed on this code (${code%, })"
done
grep -q "^#### The build" "$S/NOTES.md" || bad "NOTES.md holds no build section"
echo "checks here done"

# the cluster
there=$(remote "cd $R && sha256sum adni/stage{235,241,247,252}/score.json adni/stage212/parcels212.npz adni_bank.py \
    stage156/{region_adni,crop_gate,read_map,adni_anchors,adni_audit,shared_measures,name_content,code_to_code}.py \
    stage179/score179.py stage190/score190.py stage212/score212.py stage213/score213.py stage218/score218.py \
    stage223/score223.py stage234/score234.py stage235/{core235,score235}.py stage241/{score241,noise241}.py \
    stage243/score243.py stage245/score245.py stage247/score247.py stage252/{score252,nets252,anatomix_network}.py \
    stage254/core254.py 2>&1 || true")
while read -r file here; do
    got=$(awk -v f="$file" '$2 == f {print $1}' <<< "$there")
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd), as for stages 190, 223, 227, 235, 243, 254
    [ "$file" = stage156/region_adni.py ] && [ "$got" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ -n "$got" ] && [ "$got" = "$(sha "$here")" ] || bad "the cluster's $file is not the PC's"
done <<LIST
$(for k in 235 241 247 252; do echo "adni/stage$k/score.json $D/causal/stage$k/run/score.json"; done)
adni/stage212/parcels212.npz $D/causal/stage212/run/parcels212.npz
adni_bank.py $D/adni_bank.py
$(for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    echo "stage156/$m.py $D/causal/stage156/$m.py"; done)
$(for m in stage179/score179 stage190/score190 stage212/score212 stage213/score213 stage218/score218 stage223/score223 \
           stage234/score234 stage235/core235 stage235/score235 stage241/score241 stage241/noise241 stage243/score243 \
           stage245/score245 stage247/score247 stage252/score252 stage252/nets252 stage252/anatomix_network \
           stage254/core254; do echo "$m.py $D/causal/$m.py"; done)
LIST
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage105/anchors.csv stage138/freesurfer.csv"
need="$need stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for bank in bank_n4_96 bank_n4_96_coreg bank_n4_192; do
    need="$need $bank/bank_meta.json"
    for split in train val test; do
        for k in t1 flair ids; do need="$need $bank/${split}_$k.npy"; done
    done
done
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz stage218/exports/s${s}_160k.npz"
done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done; for d in stage156/floors stage150; do test -d \$d || echo \$d; done; \
    for n in anatomix anatomix_twin mae simclr resenc_twin; do test -s $R/stage252/networks/\$n.pt || echo networks/\$n.pt; done; \
    test -s $R/stage252/networks/parity252.json || echo networks/parity252.json")
[ -z "$missing" ] || bad "missing on the cluster: $missing"
if jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1"); then
    ! grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" || bad "a $JOB job already exists"
else
    bad "runai cannot list jobs (log in on $HOST with runai login?): $(tail -1 <<< "$jobs")"
fi
taken=$(remote "cd $R && ls -d logs/$LOG $(for f in $made; do printf 'adni/stage257/%s ' "$f"; done) 2> /dev/null || true")
[ -z "$taken" ] || bad "already on the cluster: $(echo $taken)"
if [ "$PART" = b ]; then
    remote "grep -q 'stage 257 net DONE' $R/logs/stage257-net.log 2> /dev/null" || bad "the network job's log does not say DONE"
fi
[ "$problems" = 0 ] || { echo "$problems problem(s): nothing copied or submitted"; exit 1; }
echo "checks passed"

copy() {
    local here there
    here=$(sha "$1")
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs"; exit 1; }
    run scp -q -o BatchMode=yes "$1" "$HOST:$R/$2"
    [ "${DRY:-0}" = 1 ] && return
    [ "$(remote "sha256sum $R/$2" | cut -c1-64)" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
    echo "copied $2 (${here:0:12})"
}
run remote "mkdir -p $R/stage257"
for f in $CODE; do copy "$S/$f" "stage257/$f"; done
cmd="cd $REPO && bash $D/stage257/job_s257.sh $PART >> $D/logs/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    $res --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "submitted $JOB (log $D/logs/$LOG)"
mkdir -p "$S/run"; setsid nohup bash "$S/wait_s257.sh" "$PART" >> "$S/run/wait_$PART.log" 2>&1 < /dev/null &
echo "wait_s257.sh $PART started (PID in $S/run/wait_$PART.pid)"
