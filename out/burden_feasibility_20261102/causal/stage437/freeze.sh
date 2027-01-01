#!/bin/bash
# Writes the checksums. Only before anything is sent.
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
python3 make_job437.py && for f in job_437.sh go437.sh trial437.sh; do bash -n $f || exit 1; done
sha256sum NOTES.md cluster_checks.txt make_job437.py export437.py read437.py recount437.py world437.py test_export437.py trial437.sh job_437.sh go437.sh > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
