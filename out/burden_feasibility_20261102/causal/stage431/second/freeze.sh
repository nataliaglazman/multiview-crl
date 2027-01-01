#!/bin/bash
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
python3 make_job.py && bash -n job_score431.sh || exit 1
sha256sum $(ls *.py *.sh *.txt NOTES_second.md | grep -v '^go431b.sh\|frozen_at\|submitted\|approved') > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
