#!/bin/bash
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
sha256sum -c --quiet rules.sha256 || { echo "the rules changed since they were written down"; exit 1; }
cmp export463.py ../stage463/export463.py || exit 1
/home/ng24/miniconda3/envs/monai_env/bin/python make_jobs465.py && for f in *.sh; do bash -n "$f" || exit 1; done
sha256sum $(ls *.py *.sh *.txt *.json NOTES.md | grep -v 'frozen_at\|submitted\|approved') rules.sha256 > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
