#!/bin/bash
# Rehearses the whole job on mock417.py's made-up study, in the cluster's file layout. usage: rehearse417.sh SCRIPT NAME [more arguments]
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd) T=/data/natalia/stage417_trial
C=$T/$2; B=$C/out/burden_feasibility_20261102; [ -e "$C" ] && { echo "$C exists"; exit 1; }
mkdir -p "$B"/{stage417,stage228,stage90} "$B"/adni/{stage246/extra,stage276,stage417} "$C/out/regional_pilot_20261028/shim"
cp "$S/core410.py" "$B/stage417/"; cp "$1" "$B/stage417/new417.py"; cp "$T/plan.json" "$B/stage417/plan417.json"; cp "$T/exports.json" "$B/stage417/exports417.json"; cp "$T/warm.py" "$B/stage228/"
echo "made-up rules" > "$B/stage417/RULES.md"
ln -s "$T/bank" "$B/adni/bank_n4_96"; ln -s "$T/extra" "$B/adni/stage246/extra/bank"; ln -s "$T/places" "$B/adni/stage410"; ln -s "$T/keep.npy" "$B/adni/stage276/extra_keep.npy"
{ for f in RULES.md core410.py new417.py plan417.json exports417.json; do echo "check \$H/$f $(sha256sum "$B/stage417/$f" | cut -c1-12)"; done; } > "$C/checks"
sed -e "/^CHECKS\$/{r $C/checks" -e 'd}' "$S/job417_template.sh" > "$B/stage417/job417.sh"
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH S417_GIF=${GIF:-$T/gif} S417_MORE="--least 160 ${*:3}"
time bash "$B/stage417/job417.sh" 2>&1
