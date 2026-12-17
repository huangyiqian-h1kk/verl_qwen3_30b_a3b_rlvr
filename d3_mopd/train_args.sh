#!/usr/bin/env bash
# Source inside the Slime container. D3_ARGS is passed as an array to the
# synchronous driver. Its save gate chooses real checkpoints and the stop
# boundary; --num-rollout stays 200 even in the two-rollout qualification.
d3_build_train_arguments() {
    local model_file student rollout_gpus NLAYERS FIRST_K_DENSE_REPLACE MOE_LAYER_FREQ i
    local -a MODEL_ARGS arr
    local MODEL_ARGS_ROTARY_BASE=10000000
    : "${D3_UPSTREAM:?}" "${D3_ASSETS:?}" "${D3_SAVE:?}" "${D3_R:?}" "${D3_LAYOUT:?}"
    : "${D3MOPD_IDENTITY:?}" "${D3_ATTEMPT:?}"
    case "$D3_R" in 1|4) ;; *) echo "D3_R must be 1 or 4" >&2; return 1 ;; esac
    case "$D3_LAYOUT" in
        T1|T3) rollout_gpus=8 ;;
        T4) rollout_gpus=16 ;;
        *) echo "D3_LAYOUT must be T1, T3 or T4" >&2; return 1 ;;
    esac
    model_file="$D3_UPSTREAM/scripts/models/qwen3-30B-A3B.sh"
    student=$(python3 - "$model_file" "$D3_ASSETS" "${D3_LOAD:-}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

model, root = map(Path, sys.argv[1:3])
if hashlib.sha256(model.read_bytes()).hexdigest() != "0416de824854e84ceccadd41f353693f4b4369ad26964d74883017751a5667b2":
    raise RuntimeError("Unreviewed D3 Qwen3-30B-A3B model arguments")
info = json.loads((root / "assets.json").read_bytes())
if info["data"]["train"] != str(root / "train.jsonl") or not (root / "train.jsonl").is_file():
    raise RuntimeError("Unexpected D3 train data")
student = Path(info["student"])
if not student.is_absolute() or not (student / "config.json").is_file():
    raise RuntimeError("Missing student HF checkpoint")
config = json.loads((student / "config.json").read_bytes())
rope = config.get("rope_parameters") or {}
if rope.get("rope_theta", config.get("rope_theta")) != 10_000_000:
    raise RuntimeError("Student HF rope_theta differs from the 0390 model")
if sys.argv[3]:
    base = Path(sys.argv[3])
    idx = int((base / "latest_checkpointed_iteration.txt").read_text().strip())
    # Without a native tracker, bridge mode silently starts from rollout 0.
    if idx < 0 or not (base / f"iter_{idx:07d}").is_dir() or not (
        base / "rollout" / f"global_dataset_state_dict_{idx}.pt"
    ).is_file():
        raise RuntimeError("Incomplete native D3 resume root")
print(student)
PY
    ) || return 1
    # shellcheck disable=SC1090
    source "$model_file" || return 1
    export D3MOPD_DOMAIN_MAP='math=math|if=if|conversational_pivot=conversational_pivot|logic_algorithmic=logic_algorithmic'
    export D3MOPD_RATIO_JITTER=0.30 D3MOPD_UPSTREAM="$D3_UPSTREAM" D3MOPD_ATTEMPT_DIR="$D3_ATTEMPT"
    export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 CUDA_DEVICE_MAX_CONNECTIONS=1
    D3_ARGS=(
        "${MODEL_ARGS[@]}"
        --train-backend megatron --actor-num-nodes 1 --actor-num-gpus-per-node 8
        --num-gpus-per-node 8 --rollout-num-gpus "$rollout_gpus" --rollout-num-gpus-per-engine 4
        --offload-train --distributed-timeout-minutes 60
        --hf-checkpoint "$student" --megatron-to-hf-mode bridge
        --save "$D3_SAVE" --save-interval 1 --num-rollout 200
        --update-weight-mode full --update-weights-interval 1
        --seed 42 --rollout-shuffle --rollout-seed 42
        --prompt-data "$D3_ASSETS/train.jsonl" --input-key prompt --label-key label --metadata-key metadata
        --data-source-path d3_mopd.sampler.D3DataSource
        --custom-rm-path d3_mopd.teachers.deferred
        --custom-reward-post-process-path d3_mopd.teachers.postprocess
        --rollout-batch-size 2048 --over-sampling-batch-size 2048 --global-batch-size 2048
        --n-samples-per-prompt "$D3_R" --num-steps-per-rollout "$D3_R"
        --seq-length 65536 --rollout-max-context-len 65536 --rollout-max-response-len 65536
        --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1
        # Engine headroom only. The generation hook enforces each frozen
        # per-prompt cap, including prompt + response <= 65,536 tokens.
        --sglang-context-length 65664 --sglang-mem-fraction-static 0.5
        --sglang-server-concurrency 16 --sglang-max-running-requests 16
        --sglang-chunked-prefill-size 8192 --sglang-max-prefill-tokens 8192
        --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 --context-parallel-size 1
        --expert-model-parallel-size 2 --expert-tensor-parallel-size 1 --sequence-parallel
        --qkv-format thd --balance-data --use-dynamic-batch-size
        --max-tokens-per-gpu 65536 --log-probs-max-tokens-per-gpu 65536 --log-probs-chunk-size 64
        --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
        --attention-backend flash --attention-dropout 0 --hidden-dropout 0
        --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
        --optimizer adam --lr 1e-6 --lr-decay-style constant --lr-warmup-iters 0
        --weight-decay 0.01 --adam-beta1 0.9 --adam-beta2 0.98 --adam-eps 1e-8 --clip-grad 1
        --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
        --loss-type policy_loss --advantage-estimator cispo --eps-clip 0.2 --eps-clip-high 0.2
        --use-opd --opd-type sglang --opd-kl-coef 1 --entropy-coef 0 --kl-coef 0
        --use-tis --tis-clip 2
        # R2 replays local trainer routing during backward. R3 would also
        # transport 48 layers x top-8 x 4 bytes per token via Ray and SGLang.
        --use-routing-replay
    )
    if [[ "$D3_LAYOUT" != T3 ]]; then
        D3_ARGS+=(--colocate --offload-rollout)
    fi
    if [[ -n "${D3_LOAD:-}" ]]; then
        D3_ARGS+=(--load "$D3_LOAD")
    fi
}
d3_build_train_arguments || return 1
unset -f d3_build_train_arguments
