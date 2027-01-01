# copies saved networks (weights only, no rows of people) from the cluster
cd /data/natalia/stage474/nets || exit 1
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni H=adni_n4_96_codebatch_predict0 E=c512_20k_j1p5_aeenc_scanonly
get() { [ -s $1.pt ] || { scp -q -o BatchMode=yes aicheadnode:$A/runs/$2/model_20000.pt $1.pt.part < /dev/null && mv $1.pt.part $1.pt || echo "FAILED $1"; }; }
for s in 42 1 2; do get cross_$s ${H}_small256w4_${E}_s$s; get detail_$s ${H}_aimlocal418_small256w0_${E}_s$s; done
get otherdetail_42 ${H}_aimlocal418_small256w0_itsmove_${E}_s42
get shareddetail_42 ${H}_aimlocal418_small256w0_shared_${E}_s42
echo COPIED; ls -la
