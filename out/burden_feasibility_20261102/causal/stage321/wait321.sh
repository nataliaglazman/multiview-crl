#!/bin/bash
# Stage 321 watcher, started from memory by submit321.sh. Every ten minutes: how many of the 25 runs are done and how far
# the others are. When all are done it copies the runs and logs back (synthetic data only), compares checksums and starts
# score321.sh. It trusts the runs' own logs, not Run:ai's list, which has shown running jobs as failed or left them out. A
# job that says it failed stops the watcher.
set -uo pipefail
ROOT=${S321_ROOT:-/home/ng24/projects/multiview-crl}
D=out/burden_feasibility_20261102
S=$ROOT/$D/causal/stage321
HOST=aicheadnode R=${S321_REPO:-/nfs/home/nglazman/crl-2/multiview-crl}/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M') $*"; }
cd "$ROOT" || exit 1
names=()
for cell in S_r00 F_r90 F_r60 F_r30 F_r00; do for s in 66 67 68 69 70; do
    names+=("ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_visits_${cell}_codebatch_predict1_c10_20k_a100_s$s")
done; done
while true; do
    state=$(remote "cd $R/logs && n=0; for f in ${names[*]}; do grep -qax DONE \$f.log 2> /dev/null && n=\$((n + 1)); done; \
        echo \"done \$n\"; echo \"starts \$(cat stage321_s*.log 2> /dev/null | grep -ac ' START ')\"; \
        for f in stage321_s*.log; do tail -n 1 \$f 2> /dev/null | grep -a 'JOB FAILED' | cut -c1-200; done; \
        echo \"steps \$(for f in ${names[*]}; do grep -aE '^step +[0-9]+ ' \$f.log 2> /dev/null | tail -n 1 | awk '{print \$2}'; done | sort -n | tr '\n' ' ')\"")
    say "$(tr '\n' ';' <<< "$state")"
    grep -q 'JOB FAILED' <<< "$state" && { say "a job failed; the watcher stops (nothing scored)"; exit 1; }
    [ "$(awk '$1 == "done" {print $2}' <<< "$state")" = ${#names[@]} ] && break
    sleep "${S321_POLL:-600}"
done
back=0
mkdir -p "$S/logs"
for n in "${names[@]}"; do
    mkdir -p "$D/runs/$n"
    scp -q -o BatchMode=yes "$HOST:$R/runs/$n/model.pt" "$HOST:$R/runs/$n/report.json" "$D/runs/$n/"
    scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/"
    here=$(cd "$D" && sha256sum "runs/$n/model.pt" "runs/$n/report.json" "logs/$n.log" 2> /dev/null)
    there=$(remote "cd $R && sha256sum runs/$n/model.pt runs/$n/report.json logs/$n.log")
    if [ -n "$here" ] && [ "$here" = "$there" ]; then back=$((back + 1)); else say "CHECKSUM DIFFERS: $n"; fi
done
scp -q -o BatchMode=yes "$HOST:$R/logs/stage321_s*.log" "$S/logs/"
say "copied back: $back of ${#names[@]} runs, checksums equal"
[ "$back" = ${#names[@]} ] || { say "not scoring: runs are missing"; exit 1; }
bash "$S/score321.sh"
say "wait321.sh done"
