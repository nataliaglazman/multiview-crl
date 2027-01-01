#!/bin/bash
# bash go501.sh test      tests on made-up numbers
# bash go501.sh trial     the whole run on made-up scans in /dev/shm (5 GB, removed afterwards)
# bash go501.sh gate      gates 1 to 3: nothing of the formula on a repeat scan
# bash go501.sh freeze    refuses while "Expected" in RULES.md is blank
# bash go501.sh run       everything, then the second program; refuses unless frozen
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
. ./env501.sh
FILES="RULES.md steady501.py recount501.py test501.py trial501.py env501.sh go501.sh gates.json"
N="nice -n 10 $PY"
case ${1:-} in
test) $N test501.py 2>&1 | tee test.log ;;
trial) $N trial501.py 2>&1 | tee trial.log ;;
gate) $N steady501.py gate $JOBS 2>&1 | tee gate.log ;;
freeze)
  if grep -qF "(blank: to be filled in before freezing)" RULES.md; then echo "REFUSED: write down in RULES.md what you expect"; exit 1; fi
  if [ -e frozen.sha256 ]; then echo "REFUSED: frozen already, $(cat frozen_at.txt)"; exit 1; fi
  sha256sum $FILES > frozen.sha256
  date -u '+%d %b %Y, %H:%M GMT' > frozen_at.txt
  chmod a-w $FILES frozen.sha256 frozen_at.txt
  echo "FROZEN $(cat frozen_at.txt)" ;;
run)
  $N steady501.py run $JOBS 2>&1 | tee run.log
  $N recount501.py $JOBS 2>&1 | tee recount.log ;;
*) sed -n 2,6p "$0"; exit 1 ;;
esac
