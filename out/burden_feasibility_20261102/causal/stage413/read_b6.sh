cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage413; echo 900 > /proc/self/oom_score_adj
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash ../stage418/m26/py26.sh /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage413/score30.py codes && bash ../stage418/m26/py26.sh /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage413/score30.py read; echo "exit $?"; cp read30.txt read30_withB6.txt
