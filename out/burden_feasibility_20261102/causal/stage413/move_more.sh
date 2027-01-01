#!/bin/bash
# my own finished runs and large files of stages 413 and 418 to /data, copies compared, links left at the old paths
D=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102; cd $D || exit 1; T=/data/natalia/stage413_fresh
free() { df -BG --output=avail $1 | tail -1 | tr -dc 0-9; }
one() { # path target
  [ -e "$1" ] && [ ! -L "$1" ] && [ ! -e "$2" ] || return
  [ $(free /data) -ge 45 ] || { echo "/data too full"; exit 1; }
  find "$1" -mmin -15 | grep -q . && { echo "too new: $1"; return; }
  lsof +D "$1" 2>/dev/null | grep -q . || lsof "$1" 2>/dev/null | grep -q . && { echo "in use: $1"; return; }
  mkdir -p "$(dirname "$2")"; cp -a "$1" "$2" && diff -r "$1" "$2" > /dev/null || { echo "COPY DIFFERS $1"; exit 1; }
  mv "$1" "$1.moving" && ln -s "$2" "$1" && rm -r "$1.moving" && echo "$1 -> $2" >> causal/stage413/moved_runs.txt
}
for r in $(find runs -maxdepth 1 -type d \( -name '*413_nb*' -o -name '*413[13]e*' -o -name '*418_nb*' \)); do one "$r" "$T/$r"; done
for f in $(find causal/stage413 causal/stage418 -type f -size +8M); do one "$f" "$T/files/$f"; done
echo "MOVED $(df -BG /home /data | awk 'NR > 1 {print $6, $4}' | tr '\n' ' ')"
