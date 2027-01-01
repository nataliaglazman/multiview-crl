#!/bin/bash
# Stage 331: the submit script and the watcher tried out with stand-ins for ssh, scp and runai. ROOT is the made-up tree in which rehearse_s331.sh has finished; it plays
# the cluster, its finished parts are kept, so the "job" only joins and reports.   bash mock_submit.sh ROOT PYTHON
set -euo pipefail
export ROOT=$1 REAL=$2; HERE=$(cd "$(dirname "$0")" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; export W; D=out/burden_feasibility_20261102
mkdir -p "$W/bin" "$W/pc" "$W/kept" "$ROOT/$D/adni/logs"
cat > "$W/bin/ssh" <<'SH'
#!/bin/bash
while [ "$1" = -o ]; do shift 2; done
shift; exec bash -c "$(sed "s,/nfs/home/nglazman/crl-2/multiview-crl,$ROOT,g" <<< "$*")"
SH
cat > "$W/bin/scp" <<'SH'
#!/bin/bash
[ "$1" = -q ] && shift; while [ "$1" = -o ]; do shift 2; done
exec cp "$(sed "s,^aicheadnode:/nfs/home/nglazman/crl-2/multiview-crl,$ROOT," <<< "$1")" "$(sed "s,^aicheadnode:/nfs/home/nglazman/crl-2/multiview-crl,$ROOT," <<< "$2")"
SH
cat > "$W/bin/runai" <<'SH'
#!/bin/bash
echo "$*" >> "$W/runai.txt"
case "$3" in list) echo "${MOCK_JOBS:-no workloads}" ;; submit) mv "$W/kept/stage331" "$ROOT/out/burden_feasibility_20261102/adni/stage331"; PATH=$W/pybin:$PATH bash -c "${!#}" ;; esac
SH
printf '#!/bin/bash\nexec "$@"\n' > "$W/bin/setsid"
mkdir "$W/pybin"; printf '#!/bin/bash\n[ "$1" = - ] && exec "$REAL" "$@"\nPYTHONPATH=$PYTHONPATH:$ROOT/worlds exec "$REAL" "$ROOT/worlds/world331.py" driver "$@"\n' > "$W/pybin/python"
command -v setsid > /dev/null && rm "$W/bin/setsid"
chmod +x "$W"/bin/* "$W/pybin/python"; export PATH=$W/bin:$PATH
cp "$ROOT/$D/stage331"/{pc331,graph331,check331}.py "$ROOT/$D/stage331/job_s331.sh" "$HERE"/{submit_s331,wait_s331}.sh "$W/pc/"
mv "$ROOT/$D/adni/stage331" "$W/kept/"; mv "$ROOT/$D/stage331" "$W/kept/code"; grep -v 123_S_4567 "$W/kept/stage331/logs/both_R.log" > "$W/x"; mv "$W/x" "$W/kept/stage331/logs/both_R.log"
for f in stage112b/demographics.csv stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv bank_n4_96; do mkdir -p "$ROOT/$D/adni/$f"; done
cd "$W/pc"
bash submit_s331.sh | tail -n 1 | grep "REFUSED: checks.txt" | cut -c1-60 || true
c="CHECKED"; for f in pc331.py graph331.py check331.py job_s331.sh wait_s331.sh; do c="$c $f $(sha256sum $f | cut -c1-12)"; done; echo "$c" > checks.txt
MOCK_JOBS="burden-s331 Running" DRY=1 bash submit_s331.sh | tail -n 1 || true
DRY=1 bash submit_s331.sh; [ ! -e "$ROOT/$D/stage331" ] || { echo "the dry run left a folder"; exit 1; }
S331_HOME=$W/pc S331_POLL=1 bash submit_s331.sh | tail -n 3
for _ in $(seq 60); do kill -0 "$(cat wait.pid)" 2> /dev/null || break; sleep 1; done
head -n 4 wait.log | cut -c1-160; grep -A2 "THE VERDICTS" wait.log; ls out out/logs | wc -l; cmp out/rule.txt "$ROOT/$D/adni/stage331/rule.txt" && echo "copied back whole"
grep -o "submit burden-s331.*--command" "$W/runai.txt"
bash submit_s331.sh | tail -n 1 || true
echo MOCK SUBMIT DONE
