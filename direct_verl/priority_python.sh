#!/bin/bash
# The queued 4bfed76 launcher passes its per-attempt interpreter to node.sh.
# Keep its real interpreter, CUDA probes, original request and GPU checks.
set -euo pipefail
py=/groups/gcg51557/experiments/0390_rlsd/envs/verl_mopd_482f86fd/.venv/bin/python
export PATH="${py%/*}:$PATH"
release=$(cd "$(dirname "$0")/.." && pwd -P)
old=4bfed76cbf48c85a1ce3df4091e1c5a38a716c1e
[[ -n "${PBS_JOBID:?}" && -n "${D4_MOPD_ATTEMPT:?}" && "${PWD##*/}" == "$old" ]] || exit 1
training_env() {
  [[ "$PYTHONPATH" == "$PWD:"* ]] || exit 1
  export PYTHONPATH="$release:${PYTHONPATH#*:}"
  cd "$release"
}
if [[ "${1:-} ${2:-} ${3:-} ${4:-}" == '-s -B -m direct_verl.runtime' ]]; then
  [[ "$6" == --request && "${7##*/}" == request.json ]] || exit 1
  attempt=${7%/*}
  [[ "${attempt##*/}" == "$D4_MOPD_ATTEMPT" ]] || exit 1
  if [[ "$#" == 9 && "$5" == gpu-node && "$8" == --rank ]]; then
    "$py" "$@"
    training_env
    exec "$py" -s -B -m direct_verl.priority_worker proof --attempt "$attempt" --rank "$9"
  fi
  [[ "$5" == execute && "$#" == 7 ]] || exit 1
  training_env
  exec "$py" -s -B -m direct_verl.priority_worker train --attempt "$attempt"
fi
if [[ "${1:-} ${2:-}" == '-m ray.scripts.scripts' ]]; then
  training_env
fi
exec "$py" "$@"
