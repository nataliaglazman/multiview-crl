#!/bin/bash
# Names the frozen files' checksums in the job scripts and writes frozen.sha256. Only before anything is submitted.
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
for f in NOTES.md local421.py warm.py whole421.py; do sed -i -E "s/(stage421\/$f:)[@A-Za-z0-9]+/\1$(sha256sum $f | cut -c1-12)/" job_train421.sh; done
python3 make_job421.py
sha256sum NOTES.md local421.py warm.py whole421.py boxes421.npz job_train421.sh read421.py job_score421.sh recount421.py build421.py > frozen.sha256
