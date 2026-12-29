#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py="$HOME/miniconda3/envs/py311/bin/python"
trap 'echo "[失败] 行号 $LINENO"' ERR
until grep -q 'ALL DONE' log/queue.log; do sleep 10; done
run() { echo "[$(date +%T)] $*"; "$py" "$@"; }
run train.py mlp_avg case118 24 lin 0
run train.py mlp_avg case2383 24 lin 0
run exp_time.py
run exp_slr.py case118 24 lin DP,mlp_avg_s0,mlp_traj_s0,dqn_s0,dqn_s1,dqn_s2 10 5 300
run exp_slr.py case118 96 lin DP,dqn_s0,dqn_s1,dqn_s2 10 5 300
run exp_slr.py case118 24 quad DP,dqn_s0 10 5 0
run exp_slr.py case118 96 quad DP,dqn_s0 10 5 0
run exp_slr.py case2383 24 lin DP,mlp_avg_s0,mlp_traj_s0,dqn_s0 5 5 300
run exp_slr.py case2383 96 lin DP,dqn_s0 5 5 0
echo "ALL DONE"
