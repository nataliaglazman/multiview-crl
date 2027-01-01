# copies three saved networks (weights only, no rows of people) from the cluster
cd /data/natalia/stage478/nets || exit 1
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni H=adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aerecon_scanonly
for s in 42 1 2; do [ -s autodetail_$s.pt ] || { scp -q -o BatchMode=yes aicheadnode:$A/runs/${H}_s$s/model_20000.pt autodetail_$s.pt.part < /dev/null && mv autodetail_$s.pt.part autodetail_$s.pt || echo "FAILED $s"; }; done
ls -la | awk 'NR > 3 {print $5, $9}'; echo COPIED
