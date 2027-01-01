#!/bin/bash
# Names the checksums in the job scripts and writes frozen.sha256. Only before anything is submitted.
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
python3 make_jobs443.py || exit 1
sha256sum $(ls *.py *.sh NOTES.md saved443.txt cluster_checks.txt | grep -v '^test_go\|^freeze') > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
