#!/bin/bash
# Checks the rules and the job scripts once more and writes frozen.sha256.   bash freeze464.sh
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
sha256sum -c --quiet rules.sha256 || { echo "the rules changed since they were written down"; exit 1; }
for f in export463.py score463.py recount463.py; do cmp "$f" "../stage463/$f" || exit 1; done
cp job_adni464.sh "/tmp/job_adni464.$$" && /home/ng24/miniconda3/envs/monai_env/bin/python make_jobs464.py && cmp job_adni464.sh "/tmp/job_adni464.$$" || { echo "job_adni464.sh is not what make_jobs464.py writes"; exit 1; }
rm "/tmp/job_adni464.$$"; for f in *.sh; do bash -n "$f" || exit 1; done
sha256sum $(ls *.py *.sh *.txt *.json NOTES.md | grep -v 'frozen_at\|submitted\|approved\|go_now\|tried_') rules.sha256 > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
