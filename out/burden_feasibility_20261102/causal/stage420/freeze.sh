#!/bin/bash
# Names the frozen files' checksums in the job scripts and writes frozen.sha256. The rules and the first job are frozen first (frozen_first.sha256); the training code only before a training is submitted.
cd "$(dirname "$0")" || exit 1; ! grep -q s420-own submitted.txt 2> /dev/null || { echo "already submitted"; exit 1; }
for f in NOTES.md local420.py warm.py whole420.py style420.py; do sed -i -E "s/(stage420\/$f:)[@A-Za-z0-9]+/\1$(sha256sum $f | cut -c1-12)/" job_train420.sh job_style420.sh; done
python3 make_jobs420.py
sha256sum NOTES.md local420.py warm.py whole420.py style420.py job_train420.sh job_style420.sh read420.py job_first420.sh job_final420.sh recount420.py build420.py > frozen.sha256
if [ -e frozen_first.sha256 ]; then sha256sum -c --quiet frozen_first.sha256 || { echo "THE RULES OR THE FIRST JOB CHANGED"; exit 1; }
else sha256sum NOTES.md read420.py job_first420.sh job_final420.sh recount420.py > frozen_first.sha256; fi
