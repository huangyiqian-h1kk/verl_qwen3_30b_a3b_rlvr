#!/bin/bash
set -euo pipefail
umask 077
export PS4='+ $(date -u +%Y%m%dT%H%M%SZ) '
set -x
cd "$D3_RELEASE"
export HOME=/tmp/home TMPDIR=/tmp RAY_TMPDIR=/tmp/r D3_GPU_NODE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 RAY_USAGE_STATS_ENABLED=0 TORCH_EXTENSIONS_DIR=/tmp/extensions
export CUDA_DEVICE_MAX_CONNECTIONS=1 SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
mkdir -p "$RAY_TMPDIR" "$HOME" "$TORCH_EXTENSIONS_DIR"
export PYTHONPATH="$D3_RELEASE:$D3_UPSTREAM:/root/Megatron-LM:/sgl-workspace/sglang/python:${PYTHONPATH:-}"
if [[ "$D3_TASK" == env ]]; then
    export D3_R=1 D3_LAYOUT=T1 D3_SAVE="$D3_ATTEMPT/probe" D3_LOAD="" D3MOPD_IDENTITY=probe
    export D3MOPD_IDENTITY=1004bfef3dc2916ac57860bb92a3f5114cac88795ddbb39f852717cf739228a6
    python3 -m d3_mopd.probe
else
    source "$D3_RELEASE/d3_mopd/plan.sh"
    if [[ $D3_RANK == 0 ]]; then python3 -m d3_mopd.training; fi
fi
source "$D3_RELEASE/d3_mopd/train_args.sh"
python3 -m d3_mopd.preflight -- "${D3_ARGS[@]}"
trap 'rc=$?; trap - EXIT; if [[ $D3_RANK == 0 ]]; then echo "$rc" > "$D3_ATTEMPT/ray_finished"; fi; timeout 45s ray stop --force || true; exit "$rc"' EXIT
ip=$(python3 -c 'import socket;print(socket.gethostbyname(socket.gethostname()))')
if [[ $D3_RANK == 0 ]]; then
    port=$(python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1]);s.close()')
    ray start --head --node-ip-address="$ip" --port="$port" --temp-dir=/tmp/r --num-gpus=8 \
        --min-worker-port=24000 --max-worker-port=28000 --object-store-memory=137438953472 --disable-usage-stats --include-dashboard=false
    export RAY_ADDRESS="$ip:$port"
    echo "$RAY_ADDRESS" > "$D3_ATTEMPT/ray.tmp"
    mv "$D3_ATTEMPT/ray.tmp" "$D3_ATTEMPT/ray_address"
    python3 -u -m d3_mopd.driver "${D3_ARGS[@]}"
else
    set +x
    until [[ -s "$D3_ATTEMPT/ray_address" ]]; do
        [[ $SECONDS -lt 900 && ! -f $D3_ATTEMPT/ray_finished ]] || exit 87
        sleep 3
    done
    set -x
    ray start --address="$(cat "$D3_ATTEMPT/ray_address")" --node-ip-address="$ip" --num-gpus=8 \
        --min-worker-port=24000 --max-worker-port=28000 --object-store-memory=137438953472 --disable-usage-stats
    set +x
    until [[ -e "$D3_ATTEMPT/ray_finished" ]]; do sleep 5; done
fi
