#!/bin/bash
# Wait for complete matched triplets, then submit scoring and copy only aggregates.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage282
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
O=$R/adni/stage282
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    local row
    row=$(remote "runai training standard describe $1 --project nglazman 2>&1 |
        awk '/^Phase:/{p=\$2} /Running Pods:/{r=\$3} /workload not found/{p=\"NotFound\"} END{print p, r}'") || return 1
    case "${row#* }" in [1-9]*) echo Running;; *) echo "${row%% *}";; esac
}
declare -A terminal done
keys="H_42 H_1 H_2 C_42 C_1 C_2 F_42 F_1 F_2"
for key in $keys; do terminal[$key]=0; done[$key]=0; done
while true; do
    pending=0
    for key in $keys; do
        if [ "${done[$key]}" = 1 ]; then continue; fi
        arm=${key%_*}; s=${key#*_}
        if remote "test -f $O/DONE_${arm}_s$s"; then done[$key]=1; echo "$key done"; continue; fi
        pending=$((pending+1))
        phase=$(phase_of "burden-s282-$(echo "$arm" | tr A-Z a-z)-s$s" || true)
        case "$phase" in Failed|Error|NotFound|Succeeded|Completed)
            terminal[$key]=$((terminal[$key]+1))
            if [ "${terminal[$key]}" -ge 3 ]; then
                if remote "test -f $O/DONE_${arm}_s$s"; then done[$key]=1; else
                    echo "$key terminal ($phase) without DONE; incomplete matched panel; no scoring"
                    exit 1
                fi
            fi;;
            *) terminal[$key]=0;;
        esac
    done
    echo "$(date '+%F %T') $pending branches pending"
    [ "$pending" -eq 0 ] && break
    sleep 300
done
jobs=$(remote "runai training standard list --project nglazman 2>&1")
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then exit 1; fi
if ! grep -q 'burden-s282-score' <<< "$jobs"; then
    command="cd $REPO && bash $D/stage282/job_score.sh > $D/adni/stage282/logs/job_score.log 2>&1"
    remote "runai training standard submit burden-s282-score --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node h1 --exclude-node h2 --exclude-node h3 \
        --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$command\""
fi
lost=0
until remote "grep -q '^stage 282 scoring DONE$' $O/logs/job_score.log"; do
    phase=$(phase_of burden-s282-score || true)
    case "$phase" in Failed|Error|NotFound|Succeeded|Completed)
        lost=$((lost+1)); [ "$lost" -lt 3 ] || { echo "Scoring incomplete: $phase"; exit 1; };;
        *) lost=0;;
    esac
    sleep 120
done
for file in score.json rules.txt; do
    checksum=$(remote "test -s $O/$file && ! grep -aEq '[0-9]{3}_S_[0-9]{3,5}' $O/$file && sha256sum $O/$file")
    scp -q -o BatchMode=yes "$HOST:$O/$file" "$S/$file"
    test "${checksum%% *}" = "$(sha256sum "$S/$file" | cut -d' ' -f1)"
done
echo "stage 282 scoring collected"
