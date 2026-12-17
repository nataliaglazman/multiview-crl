#!/bin/bash
# Stage 250: the folder the scoring tools open on the PC. They take the bank from each run's report.json, and the new
# runs record the cluster's 20,000-subject bank, which the PC cannot hold. This makes a folder of that name that links to
# the main bank: the same validation and test files, and the first 2,000 of the 20,000 training subjects (the tools use
# training subjects only for rho1 and for the training side of the top-1 gap, as they did for the reference).
#   bash causal/stage250/scoring_view.sh [VIEW [MAIN]]
set -euo pipefail
D=$(cd "$(dirname "$0")/../.." && pwd)
VIEW=${1:-$D/bank_causal_nofield_fixedpos_n20k}
MAIN=${2:-$D/bank_causal_nofield_fixedpos}
if [ -e "$VIEW" ]; then
    grep -q "scoring view" "$VIEW/README.md" 2> /dev/null || { echo "$VIEW exists and is not a scoring view"; exit 1; }
    echo "scoring view already there"
    exit 0
fi
mkdir "$VIEW"
for f in "$MAIN"/*.npy "$MAIN"/*.npz; do ln -s "$(realpath --relative-to="$VIEW" "$f")" "$VIEW/$(basename "$f")"; done
cat > "$VIEW/README.md" << 'TXT'
This is a scoring view, not the 20,000-subject bank (stage 250). Every file links to bank_causal_nofield_fixedpos, so
its training split holds 2,000 subjects: the first 2,000 of the 20,000 that stage 250's codes were trained on. The
validation and test files are the same in both banks. The full bank is only on the cluster, under the same name. Do not
train on this folder.
TXT
echo "made the scoring view with $(ls "$VIEW" | grep -c np) links"
