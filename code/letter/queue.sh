#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py="${PYTHON:-python}"
trap 'echo "[failed] line $LINENO"' ERR
while read -r args; do
  echo "[$(date +%T)] $args"
  "$py" train.py $args
done <<'JOBS'
mlp_iid case118 24 lin 0
mlp_traj case118 24 lin 0
mlp_traj case118 96 lin 0
dqn case118 96 lin 0
dqn case118 24 lin 0
dqn case118 96 quad 0
dqn case118 24 quad 0
dqn case118 96 lin 1
dqn case118 24 lin 1
dqn case118 96 lin 2
dqn case118 24 lin 2
dqn case2383 24 lin 0
mlp_traj case2383 24 lin 0
dqn case2383 96 lin 0
JOBS
echo "ALL DONE"
