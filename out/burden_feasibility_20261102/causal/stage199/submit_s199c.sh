#!/bin/bash
# Stage 199's run 3 (amendment A2 in causal/stage199/NOTES.md: the dense readout): one Slurm GPU job on CREATE, the
# user said yes. The working copy /scratch/users/k24058220/crl199 holds code and inputs copied from the Run:ai
# repository. Read-only checks first: test_supervise199.py passed (A2 log); stage 156's score.json holds no subject ID;
# every input file on CREATE has the same SHA-256 as on Run:ai; the copied warm.py is 69506dc92387 and its reference
# flags are the PC's; stage 156's modules there equal the PC's (region_adni.py: the cluster's recorded copy); stage 179's
# score179.py and models/dense_readout.py there are the PC's; no s199c job is queued and no result exists. Then it
# copies supervise199.py, job_s199c.sh and stage 156's score.json into stage199c/ (checksums checked), submits with
# sbatch, and starts wait_s199c.sh. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage199
HOST=create
REPO=/scratch/users/k24058220/crl199
R=$REPO/$D
AIC=/nfs/home/nglazman/crl-2/multiview-crl/$D/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { timeout 600 ssh -o BatchMode=yes "$HOST" "$@" 2> /dev/null; }
grep -q "TEST SUPERVISE199 PASSES" "$S/test_supervise199_a2.log" 2> /dev/null || { echo "the A2 test has not passed"; exit 1; }
cmp -s "$S/stage156_score.json" "$D/causal/stage156/score.json" || { echo "stage156_score.json is not stage 156's"; exit 1; }
! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/stage156_score.json" || { echo "stage 156's score.json holds a subject ID"; exit 1; }
files="bank_n4_96/manifest.csv bank_n4_96/bank_meta.json bank_n4_96/basis_t1.npz bank_n4_96/basis_flair.npz"
files="$files stage156/work/inputs.npz stage105/anchors.csv stage138/freesurfer.csv stage144/ae96/trained.npz"
files="$files stage144/ae96/untrained.npz"
for split in train val test; do for k in t1 t1_res flair ids; do files="$files bank_n4_96/${split}_$k.npy"; done; done
for s in 42 1 2; do
    files="$files stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    files="$files stage156/floors/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    files="$files stage150/c32/exports/adni_n4_96_codebatch_predict1_c32_20k_j3_s$s.npz"
    files="$files stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s$s.npz"
done
there=$(remote "cd $R/adni && sha256sum $files" | sort -k2)
here=$(timeout 900 ssh -o BatchMode=yes aicheadnode "cd $AIC && sha256sum $files" | sort -k2)
[ -n "$there" ] && [ "$there" = "$here" ] || { echo "the inputs on CREATE differ from Run:ai's:"; diff <(echo "$here") <(echo "$there") | head; exit 1; }
echo "inputs: $(wc -l <<< "$there") files, each equal to Run:ai's"
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "CREATE's warm.py is not 69506dc92387"; exit 1; }
[ "$(remote "sha256sum $R/reference/flags.txt" | cut -c1-64)" = "$(sha256sum $D/reference/flags.txt | cut -c1-64)" ] \
    || { echo "reference/flags.txt differs"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    t=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    [ "$m" = region_adni ] && [ "$t" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$t" ] || { echo "stage156/$m.py differs"; exit 1; }
done
[ "$(remote "sha256sum $R/stage179/score179.py" | cut -c1-64)" = "$(sha256sum $D/causal/stage179/score179.py | cut -c1-64)" ] \
    || { echo "stage179/score179.py differs"; exit 1; }
[ "$(remote "sha256sum $REPO/models/dense_readout.py" | cut -c1-64)" = "$(sha256sum models/dense_readout.py | cut -c1-64)" ] \
    || { echo "models/dense_readout.py differs"; exit 1; }
remote "test ! -e $R/stage90/warm.py && test ! -e $R/stage156/warm.py && test ! -e $R/stage179/warm.py" \
    || { echo "a warm.py would shadow the copied one"; exit 1; }
! remote "squeue -h -u \$USER -n s199c" | grep -q . || { echo "an s199c job is already queued"; exit 1; }
! remote "test -e $R/adni/stage199c/score.json" || { echo "adni/stage199c/score.json already exists"; exit 1; }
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
run remote "mkdir -p $R/stage199c $R/logs"
copy "$S/supervise199.py" stage199c/supervise199.py
copy "$S/job_s199c.sh" stage199c/job_s199c.sh
copy "$S/stage156_score.json" stage199c/stage156_score.json
if [ "${DRY:-0}" = 1 ]; then echo "+ sbatch $R/stage199c/job_s199c.sh"; echo "dry run: nothing copied or submitted"; exit 0; fi
job=$(remote "sbatch --parsable $R/stage199c/job_s199c.sh" | tail -1)
[[ "$job" =~ ^[0-9]+$ ]] || { echo "sbatch did not return a job id: $job"; exit 1; }
mkdir -p "$S/run3"
echo "$job" > "$S/run3/job.id"
echo "submitted Slurm job $job (log $R/logs/stage199c.log)"
setsid nohup bash "$S/wait_s199c.sh" >> "$S/run3/wait.log" 2>&1 < /dev/null &
echo "wait_s199c.sh started (PID in $S/run3/wait.pid)"
