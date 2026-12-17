#!/bin/bash
# Watches stage 245's CPU job (burden-s245) from the PC every 5 minutes. When its log says DONE, copies back only
# score.json, rules.txt, avg245.npz and the job log, each checked for a subject ID (avg245.npz: its keys, and only 2-D
# float or bool slices). one_person/ is never copied. Stops on FAILED, a traceback, a failed job or a job gone three
# polls in a row (Run:ai's describe says "not found" for new jobs too). The job always exits 0, so a crash shows as
# FAILED in its log, not as a Run:ai retry. Writes its PID to wait.pid.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage245/run
mkdir -p "$S/logs"
echo $$ > "$S/wait.pid"
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s245
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
state_of() {
    local d s
    d=$(remote "runai training standard describe $JOB --project nglazman 2>&1")
    s=$(grep -m1 -E "^Phase:" <<< "$d" | awk '{print $2}')
    [ -z "$s" ] && grep -qi "not found" <<< "$d" && s="not found"
    echo "${s:-?}"
}
npz_ok() {
    /usr/bin/python3 -c "import re, sys, numpy as np
z = np.load(sys.argv[1])
for k in z.files:
    assert not re.search(r'[0-9]{3}_S_[0-9]{3,5}', k), 'a key holds a subject ID'
    assert re.fullmatch(r'(mask|domain)\|GEO256_\d{3}|(T1|FLAIR)\|GEO256_\d{3}\|(mean_1mm|mean_2mm|sd_1mm|sd_2mm|sd_fine)', k), k
    assert z[k].ndim == 2 and z[k].dtype in (np.float32, np.bool_), (k, z[k].shape, z[k].dtype)" "$1"
}
gone=0
while true; do
    log=$(remote "tail -3 $R/logs/stage245.log 2> /dev/null; grep -c Traceback $R/logs/stage245.log 2> /dev/null")
    st=$(state_of)
    line="$(date +%H:%M) | $JOB $st: $(echo "$log" | tail -2 | head -1 | cut -c1-110)"
    if grep -q "stage 245 DONE" <<< "$log"; then
        echo "$line"
        for f in score.json rules.txt; do
            scp -q -o BatchMode=yes "$HOST:$R/adni/stage245/$f" "${S:?}/$f.part" || { echo "copy of $f failed"; exit 1; }
            if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/$f.part"; then rm -f "${S:?}/$f.part"; echo "$f holds a subject ID"; exit 1; fi
            mv "$S/$f.part" "$S/$f"
        done
        if remote "test -s $R/adni/stage245/avg245.npz"; then
            scp -q -o BatchMode=yes "$HOST:$R/adni/stage245/avg245.npz" "$S/avg245.part.npz" || { echo "copy of avg245.npz failed"; exit 1; }
            if npz_ok "$S/avg245.part.npz"; then mv "$S/avg245.part.npz" "$S/avg245.npz"
            else rm -f "${S:?}/avg245.part.npz"; echo "avg245.npz is not as expected; not kept"; exit 1; fi
        fi
        scp -q -o BatchMode=yes "$HOST:$R/logs/stage245.log" "$S/logs/stage245.log.part" || { echo "copy of the log failed"; exit 1; }
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/logs/stage245.log.part"; then
            rm -f "${S:?}/logs/stage245.log.part"; echo "the log holds a subject ID; not kept"
        else
            mv "$S/logs/stage245.log.part" "$S/logs/stage245.log"
        fi
        echo "$(date +%H:%M) copied back score.json, rules.txt, avg245.npz and the log"; exit 0
    fi
    grep -q "stage 245 FAILED" <<< "$log" && { echo "$line"; echo "stage 245 failed: $(grep FAILED <<< "$log")"; exit 1; }
    if [ "$(tail -1 <<< "$log")" != 0 ] && [ -n "$(tail -1 <<< "$log")" ]; then echo "$line"; echo "traceback in the log"; exit 1; fi
    [ "${st,,}" = failed ] && { echo "$line"; echo "$JOB failed"; exit 1; }
    if [ "${st,,}" = "not found" ] && ! grep -q "DONE" <<< "$log"; then
        gone=$((gone + 1))
        [ "$gone" -ge 3 ] && { echo "$line"; echo "$JOB gone"; exit 1; }
    else
        gone=0
    fi
    echo "$line"
    sleep 300
done
