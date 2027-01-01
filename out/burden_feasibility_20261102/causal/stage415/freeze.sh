#!/bin/bash
# Names the frozen files' checksums in the job scripts and writes frozen.sha256. Only before anything is submitted.
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
h() { sha256sum "$1" | cut -c1-12; }
sed -i -E "s/(stage415\/NOTES.md:)[@A-Za-z0-9]+/\1$(h NOTES.md)/; s/(stage415\/local415.py:)[@A-Za-z0-9]+/\1$(h local415.py)/; s/(stage415\/warm.py:)[@A-Za-z0-9]+/\1$(h warm.py)/; s/(stage415\/whole415.py:)[@A-Za-z0-9]+/\1$(h whole415.py)/" job_train415.sh
python3 make_job415.py
sha256sum NOTES.md local415.py warm.py whole415.py job_train415.sh read415.py job_score415.sh recount415.py build415.py > frozen.sha256
