#!/bin/bash
# Run from the Mac terminal. Reserve the number on the PC before copying files.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
S=out/burden_feasibility_20261102/causal/stage282
PC=${PC:-mark-pc}
if [ "${DRY:-0}" = 1 ]; then
    echo "Would reserve stage 282, copy scripts to $PC, then submit from the PC."
    DRY=1 bash "$S/submit_s282.sh"
    exit
fi
ssh "$PC" 'cd ~/projects/multiview-crl && python3 -' < "$S/reserve282.py"
scp "$S"/*.py "$S"/*.sh "$S"/NOTES.md "$PC:~/projects/multiview-crl/$S/"
ssh "$PC" "cd ~/projects/multiview-crl && bash $S/submit_s282.sh"
