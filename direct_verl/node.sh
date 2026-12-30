#!/bin/bash
# One process per exclusive eight-GPU node; never run this on a login node.
set -euo pipefail
mopd_request=${1:?}
mopd_folder=$(dirname "$mopd_request")
mopd_rank=${OMPI_COMM_WORLD_RANK:?MPI allocation required}
mopd_python=$(cat "$mopd_folder/python.txt")
mopd_ray_started=0
mopd_memory_pid=
cleanup() {
  mopd_status=$?
  trap - EXIT INT TERM
  if [[ "$mopd_rank" == 0 ]]; then
    printf '%s\n' "$mopd_status" > "$mopd_folder/finished.tmp"
    mv "$mopd_folder/finished.tmp" "$mopd_folder/finished"
  fi
  if [[ "$mopd_ray_started" == 1 ]]; then
    "$mopd_python" -m ray.scripts.scripts stop --force > "$mopd_folder/ray_stop_$mopd_rank.log" 2>&1 || true
  fi
  if [[ -n "$mopd_memory_pid" ]]; then
    kill "$mopd_memory_pid" 2>/dev/null || true
    wait "$mopd_memory_pid" 2>/dev/null || true
  fi
  exit "$mopd_status"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export D4_MOPD_ATTEMPT
D4_MOPD_ATTEMPT=$(basename "$mopd_folder")
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
# Both packages come from this experiment's immutable snapshot/pinned upstream.
export PYTHONPATH
unset D4_MOPD_EXECUTION_RECORD
PYTHONPATH=$("$mopd_python" -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["release"]+":"+r["verl_src"])' "$mopd_request")
cd "${PYTHONPATH%%:*}"
if [[ "$mopd_folder" == */diagnostics/direct_p01_*/[ab]*/attempts/* ||
      "$mopd_folder" == */diagnostics/direct_pack0_*/a0/attempts/* ||
      "$mopd_folder" == */diagnostics/direct_pack22_*/a10/attempts/* ]]; then
  export DIRECT_P01_DIR="${mopd_folder%/attempts/*}"
  export DIRECT_P01_CASE="${DIRECT_P01_DIR##*/}"
fi
unset PYTHONHOME
source "$PWD/d4_mopd/cuda_runtime.sh"
export RAY_TMPDIR="${PBS_LOCALDIR:?}/r"
mkdir -p "$RAY_TMPDIR"
# PBS_LOCALDIR already isolates each job on each node. Ray adds a session name;
# including the full attempt UUID here would exceed Linux's AF_UNIX limit.
"$mopd_python" -I - "$RAY_TMPDIR" <<'PY'
import os
import sys
path = sys.argv[1] + "/session_9999-12-31_23-59-59_999999_2147483647/sockets/plasma_store"
size = len(os.fsencode(path))
if size > 107:
    raise RuntimeError(f"Ray socket path needs up to {size} bytes (>107); PBS_LOCALDIR is too long: {sys.argv[1]}")
print(f"[0390] Ray temp directory: {sys.argv[1]}; socket path budget: {size}/107 bytes", flush=True)
PY
# Drop MPI rank variables before spawning Ray/torch distributed workers.
while IFS='=' read -r mopd_env _; do
  case "$mopd_env" in OMPI_*|PMI_*|PMIX_*|MPI_*) unset "$mopd_env" ;; esac
done < <(env)
# Sample the entire physical allocation, including initialization and native
# save/restore/synchronization. These are 250 ms samples, not exact CUDA peaks.
# Keep one CSV per physical node; GPU UUIDs prevent confusing local indices.
  TZ=UTC nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=250 \
    > "$mopd_folder/gpu_memory_${mopd_rank}.csv" 2> "$mopd_folder/gpu_memory_${mopd_rank}.stderr" &
  mopd_memory_pid=$!
"$mopd_python" -s -B -m direct_verl.runtime gpu-node --request "$mopd_request" --rank "$mopd_rank"
mopd_ip=$("$mopd_python" -c 'import socket; print(socket.gethostbyname(socket.gethostname()))')
if [[ "$mopd_rank" == 0 ]]; then
  mopd_port=$("$mopd_python" -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
  "$mopd_python" -m ray.scripts.scripts start --head --node-ip-address="$mopd_ip" --port="$mopd_port" \
    --num-gpus=8 --temp-dir="$RAY_TMPDIR" --include-dashboard=false --disable-usage-stats > "$mopd_folder/ray_start_0.log" 2>&1
  mopd_ray_started=1
  printf '%s:%s\n' "$mopd_ip" "$mopd_port" > "$mopd_folder/head_address.tmp"
  mv "$mopd_folder/head_address.tmp" "$mopd_folder/head_address"
  export RAY_ADDRESS="$mopd_ip:$mopd_port"
  "$mopd_python" -s -B -m direct_verl.runtime execute --request "$mopd_request"
else
  mopd_deadline=$((SECONDS + 900))
  until [[ -f "$mopd_folder/head_address" ]]; do
    [[ ! -f "$mopd_folder/finished" && $SECONDS -lt $mopd_deadline ]] || exit 2
    sleep 2
  done
  export RAY_ADDRESS
  RAY_ADDRESS=$(cat "$mopd_folder/head_address")
  "$mopd_python" -m ray.scripts.scripts start --address="$RAY_ADDRESS" --node-ip-address="$mopd_ip" \
    --num-gpus=8 --disable-usage-stats > "$mopd_folder/ray_start_$mopd_rank.log" 2>&1
  mopd_ray_started=1
  until [[ -f "$mopd_folder/finished" ]]; do sleep 2; done
  exit "$(cat "$mopd_folder/finished")"
fi
