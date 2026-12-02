#!/bin/bash
# Stage 80's interim scoring: the seven failing backbones' sources and heads only (rule R1 and control's repair rate),
# as soon as all 14 of their heads exist. The full scoring (run_parallel.sh) waits for this one.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage80
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k
FAILING="42 4 7 8 9 14 15"
heads() { for s in $FAILING; do case $s in 42) n=$P ;; 4) n=${P}_s4 ;; *) n=${P}_a100_s$s ;; esac
    for arm in control suff; do [ -f $S/runs/${n}_refit80_$arm/model.pt ] && echo x; done; done | wc -l; }
for i in $(seq 360); do [ "$(heads)" -ge 14 ] && break; sleep 30; done
echo "$(date +%H:%M) $(heads) of 14 failing-backbone heads present"
SEEDS="$FAILING" TAG=_failing bash $S/run_stage80.sh > $S/run_failing.log 2>&1
tail -12 $S/run_failing.log
