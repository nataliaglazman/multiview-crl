#!/bin/bash
# Stage 326: may the test run on these scans, by the rules written before any pilot was read (NOTES.md, "The training length changed", rule 5)?
# Prints why and ends with 0 (yes) or 1 (no).   bash causal/stage326/allowed326.sh s326a10        (ROOT: only for tests)
#   s326a20, s326a10   the long pilot on those scans still misses both features at its end
#   s326a40            the spot alone. No long pilot has learned the spot, and either E's network does not lose sulcal width even at 10%, or the
#                      user has chosen it (their words, 20 characters or more, in gates/s326a40/word.txt; NOTES.md, 23 Dec 17:12 and 22:45)
set -uo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}" || exit 1
S=out/burden_feasibility_20261102/causal/stage326
P=$S/pilot
TAG=${1:?usage: allowed326.sh TAG}
word() { grep -h "THE PILOT'S RULE:" "$@" 2> /dev/null; }
case $TAG in
    s326a20 | s326a10)
        grep -qx "  THE TEST MAY START: yes" $P/${TAG#s326a}/read.txt 2> /dev/null || { echo "no: the long pilot on $TAG has not found both features missed"; exit 1; }
        echo "yes: the long pilot on $TAG still misses both features" ;;
    s326a40)
        grep -q "; the spot is still missed$" <<< "$(word $P/20/read.txt)" || { echo "no: the long pilot at 20% does not say that the spot is still missed"; exit 1; }
        if [ -e $P/10/read.txt ]; then grep -q "; the spot is still missed$" <<< "$(word $P/10/read.txt)" || { echo "no: the pilot at 10% does not say that the spot is still missed"; exit 1; }; fi
        chosen=$(tr '\n' ' ' 2> /dev/null < $S/gates/s326a40/word.txt || true)
        if grep -qE "RULE: (too strong|sulcal width is )" <<< "$(word $P/10/early.txt $P/10/read.txt)"; then
            echo "yes: the spot alone; sulcal width is not lost even at 10%, the spot is still missed"
        elif [ "$(tr -d '[:space:]' <<< "$chosen" | wc -c)" -ge 20 ]; then
            echo "yes: the spot alone, the spot is still missed; the user: $chosen"
        else
            echo "no: the pilot at 10% has not shown that sulcal width is learned there, and the user has not chosen the spot alone"; exit 1
        fi ;;
    *) echo "no: unknown scans $TAG"; exit 1 ;;
esac
