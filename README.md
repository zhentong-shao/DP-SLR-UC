# DP-SLR-UC

Code for the letter *Fast Exact Dynamic Programming for Surrogate Lagrangian Relaxation in Unit Commitment: When Does Learning Help?*

The unit subproblems of surrogate Lagrangian relaxation (SLR) are solved by three methods within the same algorithm:

- exact dynamic programming (DP) with a pruning rule, for linear and quadratic costs
- a deep Q-network (DQN), with one network per unit
- a multilayer perceptron (MLP), with one network per unit

## Files

| Path | Content |
|---|---|
| `code/data/` | Test systems |
| `code/letter/lib/dp.py` | Exact DP |
| `code/letter/lib/dqn.py`, `mlp.py`, `milp.py` | DQN, MLP, and MILP subproblem solvers |
| `code/letter/lib/slr.py` | SLR algorithm |
| `code/letter/lib/recover.py` | Recovery of feasible schedules |
| `code/letter/log/*.json` | Results used in the letter |
| `results/fig_main.pdf` | Main figure |

## Requirements

The code was tested with Python 3.11 and these packages:

```bash
pip install numpy==2.4.6 scipy==1.17.1 numba==0.68.1 torch==2.16.0 gurobipy==14.0.0 matplotlib==3.11.2
```

A Gurobi license is needed for the MILP solver, the DP test, and schedule recovery. The timing scripts `exp_time.py` and `exp_batch.py` use the PyTorch `mps` device, so they need a Mac with Apple silicon.

## Quick check

Run all commands in `code/letter/`.

```bash
python test_dp.py   # compare DP with Gurobi
python plot.py      # draw the figure from the saved results
```

## Full experiments

The price samples and trained networks are not included because of their size. Create them first.

1. Generate the price samples:

```bash
python gen_data.py case118 24 lin
python gen_data.py case118 24 quad
python gen_data.py case118 96 lin
python gen_data.py case118 96 quad
python gen_data.py case2383 24 lin
python gen_data.py case2383 96 lin
```

2. Train the networks. This takes many core-hours:

```bash
./queue.sh
```

3. Run the experiments:

```bash
./queue2.sh
python exp_batch.py
```

These steps overwrite the JSON files in `log/`. Computing times depend on the machine. To use another Python interpreter in the shell scripts, set `PYTHON`, for example `PYTHON=python3 ./queue.sh`.

## Data

The test systems are the IEEE 118-bus system (54 units) and the Polish 2383-bus system (327 units). Both networks are standard cases and are also distributed with MATPOWER:

R. D. Zimmerman, C. E. Murillo-Sánchez, and R. J. Thomas, "MATPOWER: Steady-State Operations, Planning, and Analysis Tools for Power Systems Research and Education," *IEEE Trans. Power Syst.*, vol. 26, no. 1, pp. 12-19, Feb. 2011.

## License

The code is released under the MIT License. See `LICENSE`.
