#!/bin/bash
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
python3 make_job.py && for f in job_*.sh go431c.sh rehearse*.sh; do bash -n $f || exit 1; done
sha256sum $(ls *.py *.sh *.txt NOTES_third.md | grep -v 'frozen_at\|submitted\|approved') > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
