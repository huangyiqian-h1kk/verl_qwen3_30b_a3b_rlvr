#!/bin/bash
set -euo pipefail
umask 077
root=/groups/gcg51557/experiments/0390_rlsd
export D3_HOME="$root/RLVR/data_mixture_rl_4d_d3_mopd" D3_ENV="$root/envs/d3_mopd_03ebd38"
export D3_RELEASE="$PWD" D3_ASSETS="$D3_HOME/assets/frozen_v1"
: "$D3_ROOT" "$D3_ATTEMPT" "$PBS_JOBID" "$PBS_LOCALDIR" "$D3_TASK" "$D3_QUEUE"
exec > >(tee -a "$D3_ATTEMPT/payload.log") 2>&1
export PS4='+ $(date -u +%Y%m%dT%H%M%SZ) '
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load gcc/13.2.0 hpcx/2.20
set -x
export D3_UPSTREAM="$D3_ATTEMPT/slime_src"
python3 -B -E -s -m d3_mopd.stage "$D3_HOME/upstream/03ebd38" "$D3_UPSTREAM"
if [[ $D3_TASK == env ]]; then
    python3 -B -E -s -m d3_mopd.image > "$D3_ATTEMPT/image.log" 2>&1
else
    python3 -B -E -s -m d3_mopd.plan
fi
[[ -s $D3_ENV/slime0614-abci.sif ]]
nodes=$(wc -l < "$D3_ATTEMPT/hosts")
case "$nodes" in
  1) bash d3_mopd/node.sh ;;
  2) mpirun -np 2 --map-by ppr:1:node --bind-to none --hostfile "$D3_ATTEMPT/hosts" \
        -x D3_ATTEMPT -x D3_GENERATION -x D3_ROOT -x D3_TASK -x D3_QUEUE -x D3_HOME -x D3_ENV -x D3_RELEASE -x D3_UPSTREAM \
        -x D3_ASSETS -x PBS_LOCALDIR -x PBS_JOBID bash "$D3_RELEASE/d3_mopd/node.sh" ;;
  *) exit 21 ;;
esac
test -f "$D3_ATTEMPT/result.json"
