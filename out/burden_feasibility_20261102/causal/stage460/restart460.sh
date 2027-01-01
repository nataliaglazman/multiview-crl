#!/bin/bash
# Only after the approval of the restart stands in approved.txt: takes the repaired files over, freezes again (the first freeze is kept in first/), replaces the changed files on the cluster (the old ones are kept there in first/). Sends nothing; then: TRY=2 bash go460.sh
set -uo pipefail
S=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage460; cd "$S" || exit 1; source ../stage368/resources.sh
stop() { echo "STOP: $*"; exit 1; }
grep -q "^Natalia.*restart" approved.txt || stop "no approval of the restart in approved.txt"
[ ! -e first ] && sha256sum -c --quiet frozen.sha256 || stop "done before, or a frozen file changed"
(cd repair && sha256sum -c --quiet repair.sha256) || stop "the repair changed after it was tested"
mkdir first && cp -p $(cut -c67- frozen.sha256) frozen.sha256 frozen_at.txt first/ || stop "the first freeze was not kept"
for f in $(cut -c67- repair/repair.sha256); do cp "repair/$f" "$f.new" && mv "$f.new" "$f" || stop "$f"; done
sha256sum $(ls *.py *.sh *.txt *.json NOTES.md | grep -v 'frozen_at\|submitted\|approved') > frozen.sha256; date '+%F %T %Z' > frozen_at.txt; cat frozen_at.txt
[ "$(remote "mkdir $R/stage460/first && cp -p $R/stage460/*.* $R/stage460/first/ && ls $R/adni/stage460/codes 2> /dev/null | wc -l" < /dev/null)" = 0 ] || stop "the cluster folder is not as expected"
for f in NOTES.md nets460.py export460.py score460.py recount460.py job_export460.sh job_score460.sh; do
    [ "$(remote "sha256sum $R/stage460/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] && continue
    scp -q -o BatchMode=yes "$f" "$HOST:$R/stage460/$f.new" < /dev/null && remote "mv $R/stage460/$f.new $R/stage460/$f" < /dev/null
    [ "$(remote "sha256sum $R/stage460/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || stop "$f was not copied whole"; echo "replaced $f"
done
echo "READY: TRY=2 bash go460.sh"
