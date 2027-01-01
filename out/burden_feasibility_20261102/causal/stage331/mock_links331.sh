#!/bin/bash
# Stage 331, the picture: the submit script and the watcher tried out with stand-ins for ssh, scp and runai. ROOT is the made-up tree in which rehearse_links331.sh
# has finished; it plays the cluster.   bash mock_links331.sh ROOT PYTHON
set -euo pipefail
export ROOT=$1 REAL=$2; HERE=$(cd "$(dirname "$0")" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; export W; D=out/burden_feasibility_20261102
mkdir -p "$W/bin" "$W/pc" "$W/kept" "$W/pybin" "$ROOT/$D/adni/logs"; rm -f "$ROOT/$D/adni/logs/stage331_links.log"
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
case "$3" in list) echo "${MOCK_JOBS:-burden-s331 Failed}" ;; submit) mv "$W/kept/links" "$ROOT/out/burden_feasibility_20261102/adni/stage331/links"; PATH=$W/pybin:$PATH bash -c "${!#}" ;; esac
SH
printf '#!/bin/bash\nexec "$@"\n' > "$W/bin/setsid"; command -v setsid > /dev/null && rm "$W/bin/setsid"
printf '#!/bin/bash\n[ "$1" = - ] && exec "$REAL" "$@"\nPYTHONPATH=$PYTHONPATH:$ROOT/worlds exec "$REAL" "$ROOT/worlds/world331.py" driver "$@"\n' > "$W/pybin/python"
chmod +x "$W"/bin/* "$W/pybin/python"; export PATH=$W/bin:$PATH
cp "$HERE"/{submit_links331,wait_links331}.sh "$W/pc/"; mv "$ROOT/$D/stage331"/{links331.py,job_links331.sh} "$W/pc/"; mv "$ROOT/$D/adni/stage331/links" "$W/kept/"; cp "$W/kept/links/links.npz" "$W/links.npz"
for f in stage112b/demographics.csv stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv bank_n4_96; do mkdir -p "$ROOT/$D/adni/$f"; done
cd "$W/pc"; echo none > checks_links.txt
echo "1. files that were not rehearsed:"; bash submit_links331.sh | tail -n 1 | cut -c1-60 || true
c="CHECKED"; for f in links331.py job_links331.sh wait_links331.sh; do c="$c $f $(sha256sum $f | cut -c1-12)"; done; echo "$c" > checks_links.txt
echo "2. such a job exists:"; MOCK_JOBS="burden-s331-links Running" DRY=1 bash submit_links331.sh | tail -n 1 || true
echo "3. dry run:"; DRY=1 bash submit_links331.sh; [ ! -e "$ROOT/$D/stage331/links331.py" ] || { echo "the dry run left a file"; exit 1; }
echo "4. submitted:"; S331_HOME=$W/pc S331_POLL=1 bash submit_links331.sh | tail -n 3
for _ in $(seq 40); do kill -0 "$(cat wait_links.pid)" 2> /dev/null || break; sleep 1; done
cut -c1-160 wait_links.log; ls out out/logs/links | wc -l; cmp out/links.npz "$ROOT/$D/adni/stage331/links/links.npz" && echo "copied back whole"
grep -o "submit burden-s331-links.*--command" "$W/runai.txt"
echo "5. a second time:"; bash submit_links331.sh | tail -n 1 || true
echo MOCK SUBMIT DONE
