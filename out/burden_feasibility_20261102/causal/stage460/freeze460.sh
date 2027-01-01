#!/bin/bash
# only after the project's assistant has read the code
cd "$(dirname "$0")" || exit 1; [ ! -s submitted.txt ] || { echo "already submitted"; exit 1; }
/home/ng24/miniconda3/envs/monai_env/bin/python make_jobs460.py && for f in *.sh; do bash -n "$f" || exit 1; done
sha256sum $(ls *.py *.sh *.txt NOTES.md | grep -v 'frozen_at\|submitted\|approved') > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt; wc -l < frozen.sha256
