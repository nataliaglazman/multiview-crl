#!/bin/bash
# Stage 306: submits ONE Run:ai A100 job of five 64-unit autoencoders, burden-s306-c64 (the user, 22 December: "yes, build and submit the 64-unit runs").
# Checks first, changing nothing: gate P passed on the PC; runai is logged in; no such job, run or log exists; the cluster's files are the checked ones.
# Then it copies two files into the cluster's new stage306/ folder and submits. DRY=1 stops after the checks.
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
D=out/burden_feasibility_20261102 S=out/burden_feasibility_20261102/causal/stage306/run HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl JOB=burden-s306-c64
R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
stop() { echo "STOP: $1"; exit 1; }
bash -n $S/job306.sh
grep -q "check stage306/train306.py $(sha256sum $S/train306.py | cut -c1-12)$" $S/job306.sh || stop "the job does not name this trainer"
[ "$(grep -c -E 'equal at step (200|120|40)' $S/gate_p.txt)" = 2 ] && grep -q "$(sha256sum $S/train306.py | cut -c1-12)" $S/gate_p.txt || stop "gate P has not passed for this trainer (gate_p.txt)"
jobs=$(remote "runai training standard list --project nglazman --page-size 400 2>&1") || stop "runai cannot list jobs: $(tail -2 <<< "$jobs")"
! grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" || stop "runai is not logged in"
! grep -q "burden-s306" <<< "$jobs" || stop "a stage 306 job already exists"
names=$(remote "ls $R/runs $R/logs"; ls $D/runs $D/logs); ! grep -q "ae_recon.*_c64_60k" <<< "$names" || stop "a stage 306 run or log already exists"
remote "test ! -e $R/stage306" || stop "the cluster already has a stage306 folder"
grep '^check ' $S/job306.sh | grep -v stage306 | sed 's/^check //' > /tmp/s306_mods.$$
bad=$(remote "cd $R && while read -r f s; do [ \"\$(sha256sum \$f | cut -c1-12)\" = \"\$s\" ] || echo \$f; done" < /tmp/s306_mods.$$); n=$(wc -l < /tmp/s306_mods.$$); rm -f /tmp/s306_mods.$$
[ -z "$bad" ] || stop "not the checked version on the cluster: $bad"
miss=$(remote "cd $R/bank_causal_nofield_fixedpos && for s in train val test; do for v in t1_04 flair t1_04_res flair_res vox zc cells; do test -s \${s}_\$v.npy || echo \${s}_\$v; done; done; test -s $R/runs/ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c16_20k_a100_s76/report.json || echo stage136")
[ -z "$miss" ] || stop "missing on the cluster: $miss"
echo "checks passed: $n shared files are the checked ones, the simulated scans are there, logged in, no such job, run or folder"
[ "${DRY:-0}" = 1 ] && exit 0
remote "mkdir -p $R/stage306/logs"
for f in train306.py job306.sh; do
    scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage306/$f"
    [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage306/$f" | cut -c1-64)" ] || stop "$f copied wrongly"
done
cmd="cd $REPO && bash $D/stage306/job306.sh 64 76 77 78 79 80 >> $D/stage306/logs/c64.log 2>&1"
remote "runai training standard submit $JOB --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --node-type A100 --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted $JOB at $(date '+%F %T')"
