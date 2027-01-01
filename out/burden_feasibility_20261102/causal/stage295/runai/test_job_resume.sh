#!/bin/bash
# Stage 295: a test of runai/job_resume.sh on the PC (the fourth amendment in NOTES.md), with 90-step runs in a
# stand-in tree that is laid out like the cluster checkout (T/repo/out/burden_feasibility_20261102/...): the cluster's
# own trainer (stage 145's copy, 69506dc92387) as warm.py, the cluster's runai_warm.sh, stage 301's three files, a
# stage 295 bank by links, and a stand-in nvidia-smi that names an A100 (job.sh refuses any other GPU; the trainer
# itself still sees the PC's GPU, at save and at resume alike).
#   bash causal/stage295/runai/test_job_resume.sh T        (T: an empty scratch folder; it is replaced)
#   REUSE=1 bash causal/stage295/runai/test_job_resume.sh T   (T from a finished full run: its seed-7 run, trained
#       unbroken by the cluster's trainer in G, becomes the reference; then C to F only. Used on 22 Dec after the first
#       full run's wait in C fired on the earlier log, so that run was stopped before its first save.)
# B: the cluster's trainer, stopped after step 60 (an unfinished run with no save, as the running jobs will leave).
# C: job script 2 starts: that run goes aside, the copy trains from step 0; stopped after step 60 (save at step 50).
# D: job script 2 starts again: the run continues from step 50 and ends in DONE. With REUSE=1 its model must equal
#    the reference's, byte for byte.
# E: job script 2 once more: the finished run is left alone.
# F: copy295.py (gate G3) on these logs.
# G: the copy made to fail at its start: the run goes aside and the cluster's trainer trains it from step 0; its
#    model must equal D's (an unbroken run by the cluster's trainer against the copy's stopped and continued run).
# H: the copy's file changed: job script 2 trains the first version's way from the start.
set -uo pipefail
T=${1:?name a scratch folder}
REPO=$(cd "$(dirname "$0")/../../../../.." && pwd)
DR=$REPO/out/burden_feasibility_20261102
PYREAL=$HOME/miniconda3/envs/monai_env/bin/python
TD=$T/repo/out/burden_feasibility_20261102
REUSE=${REUSE:-0}
if [ $REUSE = 0 ]; then
rm -rf "$T"
mkdir -p "$TD"/{logs,runs,stage295,stage301} "$T/bin" "$T/keep"
for d in data eval models training utils; do ln -s "$REPO/$d" "$T/repo/$d"; done
ln -s "$REPO/out/regional_pilot_20261028" "$T/repo/out/regional_pilot_20261028"
for f in "$DR"/*.py; do [ "$(basename "$f")" = warm.py ] || ln -s "$f" "$TD/"; done
ln -s "$DR/reference" "$TD/reference"
cp "$DR/causal/stage145/warm_1bf7c96.py" "$TD/warm.py"
scp -q -o BatchMode=yes "aicheadnode:/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/runai_warm.sh" "$TD/runai_warm.sh" || exit 1
cp "$DR/causal/stage301/warm.py" "$DR/causal/stage301/run_resumable.sh" "$DR/causal/stage301/resume301.py" "$TD/stage301/"
cp "$DR/causal/stage295/runai/job_resume.sh" "$TD/stage295/job.sh"
BANK=bank_causal_nofield_fixedpos_s295a40
mkdir "$TD/$BANK"
for f in "$DR/$BANK"/*; do ln -s "$f" "$TD/$BANK/"; done
[ -e "$TD/$BANK/READY295.json" ] || echo '{"test": true}' > "$TD/$BANK/READY295.json"
cat > "$T/bin/python" <<EOF
#!/bin/bash
if [ -n "\${FAKE_FAIL_COPY:-}" ] && [[ "\${1:-}" == */stage301/warm.py ]]; then echo "Traceback (test): the copy fails at its start"; exit 1; fi
exec $PYREAL "\$@"
EOF
cat > "$T/bin/nvidia-smi" <<EOF
#!/bin/bash
case "\$*" in *--query-gpu=name*) echo "NVIDIA A100-SXM4-40GB" ;; *) exec /usr/bin/nvidia-smi "\$@" ;; esac
EOF
chmod +x "$T/bin/python" "$T/bin/nvidia-smi"
fi
export PATH=$T/bin:$PATH S295_STEPS=90 S295_EVERY=30 S295_SAVE=25 S295_PAUSE=2 S295_THREADS=2
echo "trainers: cluster's $(sha256sum "$TD/warm.py" | cut -c1-12), copy $(sha256sum "$TD/stage301/warm.py" | cut -c1-12); job script $(sha256sum "$TD/stage295/job.sh" | cut -c1-12)"

P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295a40_abl_codebatch_predict1_c10_20k_a100
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0 --content-units 10 --contrastive-loss-type infonce --predict-weight 1"
JOB=$T/job.log
fails=0
ok() { echo "   ok: $1"; }
bad() { echo "   FAILED: $1"; fails=$((fails + 1)); }
expect() { if eval "$2"; then ok "$1"; else bad "$1"; fi; }
until_line() {  # FILE REGEX PID [FIRST]: wait for the line (and, if given, for FIRST in the file's first line), at
    local i     # most 15 minutes, or until PID has ended
    for i in $(seq 450); do
        if grep -qaE "$2" "$1" 2> /dev/null && head -1 "$1" | grep -q -- "${4:-}"; then return 0; fi
        kill -0 "$3" 2> /dev/null || return 1
        sleep 2
    done
    return 1
}
stop_group() { kill -9 -- "-$1" 2> /dev/null; sleep 3; }
job() { setsid bash "$TD/stage295/job.sh" a40 10 "$@" >> "$JOB" 2>&1 & pid=$!; }

n=${P}_s7 log=$TD/logs/${P}_s7.log run=$TD/runs/${P}_s7
if [ $REUSE = 1 ]; then
    cp "$DR/causal/stage301/warm.py" "$TD/stage301/warm.py"
    rm -rf "$T/ref" && mkdir "$T/ref" && mv "$run" "$log" "$T/ref/" || exit 1
    : > "$JOB"
    head -1 "$T/ref/$n.log" | grep -q ': warm.py ' && [ "$(tail -1 "$T/ref/$n.log")" = DONE ] \
        || { echo "the tree's seed-7 run is not a finished run by the cluster's trainer"; exit 1; }
    echo "reference: the tree's seed-7 run, trained unbroken by the cluster's trainer"
else
echo "$(date '+%T') B: the cluster's trainer, stopped after step 60"
THREADS=2 setsid bash "$TD/runai_warm.sh" "$n" "out/burden_feasibility_20261102/$BANK" 90 30 $FLAGS --seed 7 >> "$T/b.log" 2>&1 &
pid=$!
until_line "$log" '^step +60 code volume' "$pid" || bad "B never reached step 60"
stop_group "$pid"
expect "an unfinished log by the cluster's trainer" "head -1 '$log' | grep -q ': warm.py ' && ! grep -qa '^DONE' '$log'"
fi

echo "$(date '+%T') C: job script 2; stopped after step 60"
job 7
until_line "$log" '^step +60 code volume' "$pid" stage301/warm.py || bad "C never reached step 60"
expect "the copy trains it (the log's first line)" "head -1 '$log' | grep -q 'stage301/warm.py'"
expect "a save exists" "[ -e '$run/resume.pt' ]"
echo "   the save holds step $($PYREAL "$TD/stage301/resume301.py" step "$run" 2> /dev/null)"
stop_group "$pid"
expect "an earlier run by the cluster's trainer is aside" "ls -d '$TD'/stage295/aside/${n}_[0-9]* > /dev/null 2>&1"
[ $REUSE = 1 ] || expect "the job log names the move" "grep -q 'a partial run without a usable resume.pt' '$JOB'"

echo "$(date '+%T') D: job script 2 again; the run continues"
job 7
wait "$pid"
expect "continued from step 50" "grep -q 'continuing from step 50' '$JOB'"
expect "the log says so and ends in DONE after step 90" "grep -qa 'continued on' '$log' && [ \"\$(tail -1 '$log')\" = DONE ] && grep -qaE '^step +90 code volume' '$log'"
expect "the save is gone" "[ ! -e '$run/resume.pt' ]"
expect "the job log counts it" "grep -q 'END: 1 of 1 runs finished' '$JOB'"
stamp=$(stat -c %Y "$run/model.pt")
if [ $REUSE = 1 ]; then
    if cmp -s "$run/model.pt" "$T/ref/$n/model.pt"; then
        ok "model.pt: the copy's stopped and continued run equals the cluster's unbroken run, byte for byte"
    else
        bad "model.pt differs between the copy's continued run and the cluster's unbroken run"
    fi
    diff <(grep -aE '^step' "$log" | sed 's/ [0-9.]*s\/step$//') <(grep -aE '^step' "$T/ref/$n.log" | sed 's/ [0-9.]*s\/step$//') > /dev/null \
        && ok "the step lines are the same" || bad "the step lines differ"
fi

echo "$(date '+%T') E: job script 2 once more"
job 7
wait "$pid"
expect "the finished run is left alone" "grep -q 's7: finished before this start' '$JOB' && [ \"\$(stat -c %Y '$run/model.pt')\" = '$stamp' ]"

echo "$(date '+%T') F: gate G3 on these logs"
$PYREAL -I "$DR/causal/stage295/copy295.py" --local "$TD" --steps 90 --span 50 --out "$T/check" | sed 's/^/   /'
expect "gate G3 passes here" "grep -q '\"passes\": true' '$T/check/copy_check.json'"
[ $REUSE = 1 ] && { echo "$(date '+%T') $([ $fails = 0 ] && echo 'ALL PASS (C to F)' || echo "$fails FAILED")"; exit $fails; }

echo "$(date '+%T') G: the copy fails at its start"
mv "$run" "$T/keep/" && mv "$log" "$T/keep/"
FAKE_FAIL_COPY=1 job 7
wait "$pid"
expect "the job log names the way back" "grep -q 'before its first save' '$JOB'"
expect "the failed start went aside" "ls -d '$TD'/stage295/aside/${n}_failed_* > /dev/null 2>&1"
expect "the cluster's trainer finished it" "head -1 '$log' | grep -q ': warm.py ' && [ \"\$(tail -1 '$log')\" = DONE ]"
if cmp -s "$run/model.pt" "$T/keep/$n/model.pt"; then
    ok "model.pt: the unbroken run by the cluster's trainer equals the copy's stopped and continued run, byte for byte"
else
    bad "model.pt differs between the cluster's unbroken run and the copy's continued run"
fi
diff <(grep -aE '^step' "$log" | sed 's/ [0-9.]*s\/step$//') <(grep -aE '^step' "$T/keep/$n.log" | sed 's/ [0-9.]*s\/step$//') > /dev/null \
    && ok "the step lines are the same" || bad "the step lines differ"

echo "$(date '+%T') H: the copy's file changed"
echo >> "$TD/stage301/warm.py"
n8=${P}_s8
job 8
until_line "$TD/logs/$n8.log" '^step +0 code volume' "$pid" || bad "H never reached step 0"
expect "the job log says the copy is not the named file" "grep -q \"every run trains the first version's way\" '$JOB'"
expect "the cluster's trainer runs it" "head -1 '$TD/logs/$n8.log' | grep -q ': warm.py '"
stop_group "$pid"

echo "$(date '+%T') $([ $fails = 0 ] && echo 'ALL PASS' || echo "$fails FAILED")"
exit $fails
