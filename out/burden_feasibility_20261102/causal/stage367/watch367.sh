#!/bin/bash
# ends when the job's log says how it ended
for i in $(seq 300); do ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "tail -n 4 /nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni/logs/stage367.log" > watch.txt 2>&1; grep -qaE "JOB (DONE|FAILED)|stopped \(try" watch.txt && break; sleep 60; done; cat watch.txt
