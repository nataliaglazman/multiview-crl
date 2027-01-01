#!/bin/bash
# The follow-up on made-up people: the row test, then both parts.   bash trial_why448.sh OUT
cd "$(dirname "$0")" || exit 1
eval "$(sed -n '/^N=/,/^PY=/p' trial448.sh | sed 's/; O=\$1; shift.*//')"
$PY test_why448.py "$1" $N/adni && for p in codes layers; do $PY why448b.py "$1" --adni $N/adni --part $p --jobs 6 || exit 1; done
