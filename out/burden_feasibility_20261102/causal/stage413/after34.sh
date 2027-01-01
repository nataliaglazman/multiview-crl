#!/bin/bash
# reads the 128-number networks as soon as each group has ended
cd "$(dirname "$0")" || exit 1
H=../../logs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398
ended() { for f in "$@"; do tail -c 30 $f 2>/dev/null | grep -q DONE || return 1; done; }
until ended ${H}_alike413_nb31_codebatch_predict0_c128_20k_s{7,8}.log ${H}_rebuild413_nb31_codebatch_predict0_c128_20k_s6.log; do sleep 15; done
until [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 12 ]; do sleep 5; done
bash ../stage418/m26/py26.sh $PWD/score34.py codes && bash ../stage418/m26/py26.sh $PWD/score34.py read
echo "AFTER34 ENDED"
