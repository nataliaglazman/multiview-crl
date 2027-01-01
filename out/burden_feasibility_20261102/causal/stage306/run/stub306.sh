#!/bin/bash
# Tests job306.sh's own check against stage 136's run, in the finished stand-in: a stub trainer hands back a chosen report (the same seed, then another one).
X=/home/ng24/projects/multiview-crl; T=/tmp/s306_test; R=$T/repo; D=out/burden_feasibility_20261102; P=ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c16_20k_a100_s
mkdir -p $T/stub $R/$D/runs/${P}76; cp $X/$D/runs/${P}76/report.json $R/$D/runs/${P}76/ || exit 1
cat > $T/stub/python <<'PY'
#!/bin/bash
case "$1 ${3:-}" in *train306.py*check16_s76*) mkdir -p "$3"; cp "$REF" "$3/report.json"; echo stub; exit 0;; esac
exec $HOME/miniconda3/envs/monai_env/bin/python "$@"
PY
chmod +x $T/stub/python; export PATH=$T/stub:$PATH CUDA_VISIBLE_DEVICES=; cd $R
for s in 76 77; do
    rm -rf $D/stage306/check16_s76 $D/stage306/logs/check16.txt; REF=$X/$D/runs/${P}$s/report.json KEEP=20 STEPS=40 bash $D/stage306/job306.sh 64 76 77 2>&1 | cut -c1-170 | grep -v "already done"
done
echo "third start, check already made:"; REF=none KEEP=20 STEPS=40 bash $D/stage306/job306.sh 64 76 77 2>&1 | cut -c1-120
