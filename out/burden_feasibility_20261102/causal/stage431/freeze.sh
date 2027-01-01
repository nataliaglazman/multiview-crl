#!/bin/bash
# Names the checksums in the job scripts and writes frozen.sha256. Only before anything is submitted.
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
python3 make_jobs431.py && bash -n job_export431.sh && bash -n job_score431.sh || exit 1
sha256sum $(ls *.py *.sh *.txt NOTES.md | grep -v '^go431.sh\|frozen_at\|submitted') > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
