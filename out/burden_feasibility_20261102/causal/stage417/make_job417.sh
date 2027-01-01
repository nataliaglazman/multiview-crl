#!/bin/bash
# Writes job417.sh: the template with a checksum line for each file. Run it when RULES.md and new417.py are here.
set -euo pipefail
cd "$(dirname "$0")"
{ for f in RULES.md core410.py new417.py plan417.json exports417.json; do echo "check \$H/$f $(sha256sum "$f" | cut -c1-12)"; done; sed 's/^/check /' inputs417.txt; } > checks.tmp
sed -e '/^CHECKS$/{r checks.tmp' -e 'd}' job417_template.sh > job417.sh; rm checks.tmp
bash -n job417.sh; grep -c '^check \$' job417.sh
