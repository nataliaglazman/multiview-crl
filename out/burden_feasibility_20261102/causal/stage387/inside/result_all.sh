cd "$(dirname "$0")"; H=$(head -1 out/rows1.csv | tr -d '\r')
{ echo "$H"; tail -qn +2 out/rows1.csv out/w_*.csv | tr -d '\r' | sort -u | sort -t, -k1,1 -k2,2 -k3,3n; } > out/networks.csv
cut -d, -f1,2 out/networks.csv | sort | uniq -c
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /home/ng24/miniconda3/envs/monai_env/bin/python inside387.py result out/networks.csv | tee out/result.txt
