#!/bin/bash
set -euo pipefail
umask 077
rank=${OMPI_COMM_WORLD_RANK:-0}
export D3_RANK="$rank"
stamp() { date -u +%Y%m%dT%H%M%SZ; }
export PS4='+ $(stamp) '
set -x
echo "$(hostname) $rank $PBS_JOBID"
test -d "$PBS_LOCALDIR"
test "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c H200)" -eq 8
nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu \
 --format=csv,noheader,nounits --loop-ms=500 > "$D3_ATTEMPT/gpu_$rank.csv" 2> "$D3_ATTEMPT/gpu_$rank.err" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" || true' EXIT
mkdir -p "$PBS_LOCALDIR/d3tmp"
args=()
for var in D3_ATTEMPT D3_GENERATION D3_ROOT D3_TASK D3_QUEUE D3_HOME D3_ENV D3_RELEASE D3_UPSTREAM D3_ASSETS D3_RANK PBS_JOBID; do
    args+=(--env "$var=${!var}")
done
singularity exec --pid --cleanenv --nv --no-home --pwd "$D3_RELEASE" \
    --bind "/groups:/groups,$PBS_LOCALDIR/d3tmp:/tmp" "${args[@]}" "$D3_ENV/slime0614-abci.sif" \
    bash "$D3_RELEASE/d3_mopd/container.sh" > "$D3_ATTEMPT/container_$rank.log" 2>&1
