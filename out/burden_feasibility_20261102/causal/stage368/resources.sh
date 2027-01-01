# Stage 368's Run:ai requests, as stage 330's wait330.sh
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D
NO_H="--exclude-node h1 --exclude-node h2 --exclude-node h3"
NO_A100="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
CPU="$NO_H --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G"
CUT="$NO_H --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 32G --cpu-memory-limit 64G"
GPU="$NO_A100 $NO_H --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
submit() {  # NAME LOG RESOURCES SCRIPT...
    local name=$1 log=$2 needs=$3 out; shift 3
    grep -qxF "$name" "$S/submitted.txt" 2> /dev/null && { echo "$name was already submitted"; return 0; }
    out=$(remote "runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage368/$* >> $D/adni/logs/$log 2>&1\"" 2>&1) \
        || { echo "could not submit $name: $(tail -n 1 <<< "$out" | cut -c1-200)"; return 1; }
    echo "$name" >> "$S/submitted.txt"; echo "$(date '+%F %H:%M') submitted $name"
}
