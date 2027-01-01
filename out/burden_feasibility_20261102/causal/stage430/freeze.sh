#!/bin/bash
# Names the checksums in the job scripts and writes frozen.sha256. Only before anything is submitted.
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
python3 make_job430.py && python3 make_score430.py || exit 1
sha256sum $(ls *.py *.sh *.txt *.npz NOTES.md 2> /dev/null | grep -v '^go430.sh\|frozen_at\|submitted\|approved') > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
