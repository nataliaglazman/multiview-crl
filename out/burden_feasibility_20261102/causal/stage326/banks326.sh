#!/bin/bash
# Stage 326: cuts the bank TAG into the 16 regions, or only into the ones named, and copies everything to the cluster (rules:
# causal/stage326/NOTES.md). The scans' gate must allow the part (gate_ok326.py: "01 09" is the first part).
# First the whole bank; then, region by region, mask326.py writes the region's scans beside the bank on /data (it compares
# them with the full scans as it writes; the zeros take no disk), its manifest is kept in banks/, the folder is copied, and
# every file's checksum and every link are compared with the PC's. Nothing is removed. A region already on the cluster with its
# manifest's checksums is skipped, so the script can be started again after a stop.
#   setsid nohup bash -c "$(cat causal/stage326/banks326.sh)" banks326.sh s326a10 "01 09" >> causal/stage326/logs/banks_s326a10.log 2>&1 &
set -euo pipefail
cd /home/ng24/projects/multiview-crl
TAG=${1:?usage: banks326.sh TAG [REGIONS]} REG=${2:-$(seq -w 0 15 | tr '\n' ' ')}
PART=rest; [ "$REG" = "01 09" ] && PART=first
D=out/burden_feasibility_20261102
S=$D/causal/stage326
HERE=/data/natalia/synthetic_banks/stage326
B=bank_causal_nofield_fixedpos_$TAG
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
PY=$HOME/miniconda3/envs/monai_env/bin/python
echo 850 > /proc/self/oom_score_adj
remote() { ssh -o BatchMode=yes -o ServerAliveInterval=30 "$HOST" "$@"; }
SCANS="train_t1_04.npy train_flair.npy val_t1_04.npy val_flair.npy test_t1_04.npy test_flair.npy"
LINKED="train_vox.npy train_zc.npy train_cells.npy val_vox.npy val_zc.npy val_cells.npy test_vox.npy test_zc.npy test_cells.npy causal_adj.npy bank326.json"
python3 $S/gate_ok326.py $TAG $PART || exit 1
need=$(( $(wc -w <<< "$REG") * 4 + 10 ))
[ "$(df --output=avail -B1G /data | tail -n 1 | tr -d ' ')" -ge $need ] || { echo "less than $need GB free on /data"; exit 1; }
mkdir -p $S/banks
sums() { echo "cd $1 && sha256sum $SCANS $LINKED && ls | LC_ALL=C sort"; }
if ! remote "test -e $R/$B/bank326.json"; then
    rsync -a -z -e "ssh -o BatchMode=yes" "$HERE/$B/" "$HOST:$R/$B.part/"
    remote "mv $R/$B.part $R/$B"
fi
[ "$(bash -c "$(sums $HERE/$B)")" = "$(remote "$(sums $R/$B)")" ] || { echo "the cluster's $B is not the PC's"; exit 1; }
echo "$(date '+%F %T') $B: copied, checksums equal"
for k in $REG; do
    g=g$k b=${B}_g$k m=$S/banks/manifest_${TAG}_g$k.json
    listing() { echo "cd $1 && sha256sum manifest.json $SCANS && for f in $LINKED; do echo \"\$f \$(readlink \$f)\"; done && ls | LC_ALL=C sort"; }
    if [ ! -e "$HERE/$b/manifest.json" ]; then
        [ ! -e "$HERE/$b" ] || { echo "$HERE/$b is half written: look at it first"; exit 1; }
        nice -n 5 "$PY" $S/mask326.py write "$HERE/$B" $g > $S/logs/mask_${TAG}_$g.log 2>&1 || { echo "$g: the region gate fails"; exit 1; }
    else
        "$PY" $S/mask326.py check "$HERE/$B" $g > $S/logs/mask_${TAG}_$g.log 2>&1 || { echo "$g: the region gate fails"; exit 1; }
    fi
    grep -qx "region gate $B $g: passes" $S/logs/mask_${TAG}_$g.log || { echo "$g: no line of the region gate"; exit 1; }
    cp "$HERE/$b/manifest.json" "$m"
    if ! remote "test -e $R/$b/manifest.json"; then
        rsync -a -z -S -e "ssh -o BatchMode=yes" "$HERE/$b/" "$HOST:$R/$b.part/"
        remote "mv $R/$b.part $R/$b"
    fi
    [ "$(bash -c "$(listing "$HERE/$b")")" = "$(remote "$(listing $R/$b)")" ] || { echo "$g: the cluster's copy is not the PC's"; exit 1; }
    echo "$(date '+%F %T') $g: cut (the gate passes), copied, checksums equal"
done
echo "$(date '+%F %T') BANKS DONE: $REG"
