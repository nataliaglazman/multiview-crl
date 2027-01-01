#!/bin/bash
# Names the checksums in the job scripts and writes frozen.sha256. Only before anything is submitted.
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
python3 make_score432.py && python3 sums432.py && bash -n job_train432.sh && bash -n job_score432.sh || exit 1
sha256sum $(ls *.py *.sh *.txt NOTES.md | grep -v '^go432.sh\|frozen_at\|submitted') > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
