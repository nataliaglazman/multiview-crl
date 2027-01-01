#!/bin/bash
# Writes frozen.sha256 once; never again.
cd "$(dirname "$0")" || exit 1
[ -e frozen.sha256 ] && { echo "frozen already"; exit 1; }
sha256sum RULES.md usual/warm.py auto/warm.py check422.py good422.py train.sha256 job_train422.sh job_cross422.sh read422.py sizes422.json recount422.py job_score422.sh go_train422.sh go_small422.sh > frozen.sha256
date '+%F %T' > frozen_at.txt; cat frozen_at.txt frozen.sha256
