#!/bin/bash
# Stage 354: when the trial has passed, submit the one job (run_s354.sh refuses otherwise).
cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage354 || exit 1
until grep -qE '^TRIAL DONE|Error' trial354.log; do sleep 10; done
exec bash -c "$(cat run_s354.sh)"
