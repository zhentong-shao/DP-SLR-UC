import json
import os
import pickle
import sys
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import torch

from lib.dp import UnitDP
from lib.dqn import UnitDQN, build, weights
from lib.milp import UnitMILP
from lib.mlp import UnitMLP
from lib.slr import slr
from lib.system import load_system, prepare, scenario
from exp_slr import solver

LOG = Path(__file__).resolve().parent / "log"

RUNS = [("case118", 24, "lin", ["DP", "mlp_traj_s0", "dqn_s0"]), ("case118", 96, "lin", ["DP", "mlp_traj_s0", "dqn_s0"]), ("case118", 24, "quad", ["DP", "dqn_s0"]), ("case118", 96, "quad", ["DP", "dqn_s0"]),
        ("case2383", 24, "lin", ["DP", "mlp_traj_s0", "dqn_s0"]), ("case2383", 96, "lin", ["DP", "dqn_s0"])]


def best(f, budget=1.0, least=3):
    # Smallest time of repeated runs
    t, t0 = [], time.perf_counter()
    while len(t) < least or time.perf_counter() - t0 < budget:
        a = time.perf_counter()
        f()
        t.append(time.perf_counter() - a)
    return min(t)


def prices(case, T, cost, n=20):
    # Prices visited by SLR. For horizons without data, the 24-period prices are interpolated.
    f = LOG / f"beta_{case}_{T}_{cost}.npy"
    if f.exists():
        return np.load(f)[:, 1200:1200 + n].astype(float).transpose(1, 0, 2)
    b, r = np.load(LOG / f"beta_{case}_24_{cost}.npy")[:, 1200:1200 + n].astype(float).transpose(1, 0, 2), T // 24
    h = np.arange(T) / r
    return np.stack([[np.interp(h, np.arange(24), y) for y in x] for x in b]) / r


def batched(T, n, device):
    # Lower bound of the network time: one shared network, all units in one batch, matrix products only.
    net, x = build(T).to(device), torch.randn(n, T + 3, device=device)

    @torch.no_grad()
    def f():
        s = x
        for _ in range(T):
            s = x + 0.0 * net(s)[:, :1]
        if device == "mps":
            torch.mps.synchronize()
        else:
            float(s[0, 0])
    f()
    return best(f) / n


def slr_time(case, T, cost, names, loads=5):
    # Time of complete SLR runs, one method after another on an idle machine
    base, rows = load_system(case, T, cost == "quad"), []
    for name in names:
        sol = solver(name, base, f"{case}_{T}_{cost}")
        for k in range(loads):
            s = prepare(base, scenario(base, k))
            r = min((slr(s, sol) for _ in range(2)), key=lambda x: x["time"])
            rows.append(dict(case=case, T=T, cost=cost, method=name, load=k, **{x: r[x] for x in ("time", "t_unit", "n_sub", "iters")}))
        x = rows[-loads:]
        print(case, T, cost, name, f"SLR {np.mean([r['time'] for r in x]):.3f}s units {np.mean([r['t_unit'] for r in x]):.3f}s iters {np.mean([r['iters'] for r in x]):.0f} us/sub {1e6 * sum(r['t_unit'] for r in x) / sum(r['n_sub'] for r in x):.1f}", flush=True)
    return rows


def main(horizons="24,48,96,144,192,288", case="case118"):
    out, hs, small = [], [int(x) for x in horizons.split(",")], horizons == "24"
    rows = sum((slr_time(*j) for j in RUNS[: 1 if small else None]), [])
    (LOG / ("time_slr_test.json" if small else "time_slr.json")).write_text(json.dumps(rows, indent=1, default=lambda x: x.item()))
    for cost in ("lin", "quad"):
        for T in hs:
            u = load_system(case, T, cost == "quad")["unit"]
            G, B = len(u["a"]), prices(case, T, cost)
            idx, b = np.tile(np.arange(G), len(B)), B.reshape(-1, T)
            row = dict(T=T, cost=cost)
            for name, prune in (("dp", True), ("dp_full", False)):
                s = UnitDP(u, T, prune)
                row[name] = best(lambda: s.solve(idx, b)) / len(idx)
                row[name + "_starts"] = float(s.work.sum() / len(idx) / T)
                s = UnitDP(u, T, prune, parallel=True)
                row[name + "_par"] = best(lambda: s.solve(idx, b)) / len(idx)
            torch.manual_seed(0)
            nets = [weights(build(T)) for _ in range(G)]
            f = LOG / f"net_dqn_{case}_{T}_{cost}_s0.pkl"
            if f.exists():
                nets = pickle.loads(f.read_bytes())["nets"]
            row["trained"] = f.exists()
            for tail, par in (("", False), ("_par", True)):
                s = UnitDQN(u, T, nets, parallel=par)
                row["dqn" + tail] = best(lambda: s.solve(idx, b)) / len(idx)
            if T in (24, 96) and cost == "lin":
                s = UnitMLP(u, T, pickle.loads((LOG / f"net_mlp_traj_{case}_{T}_{cost}_s0.pkl").read_bytes())["nets"])
                row["mlp"] = best(lambda: s.solve(idx, b)) / len(idx)
            for n in (9, 1136, 20000):
                row[f"shared_cpu_{n}"] = batched(T, n, "cpu")
                row[f"shared_gpu_{n}"] = batched(T, n, "mps")
            if T <= 96:
                s = UnitMILP(u, T)
                t = time.perf_counter()
                m = 2 if T == 24 else 1
                s.solve(idx[: m * G], b[: m * G])
                row["milp"] = (time.perf_counter() - t) / (m * G)
            out.append(row)
            print({k: (round(v * 1e6, 2) if isinstance(v, float) and "starts" not in k else v if not isinstance(v, float) else round(v, 2)) for k, v in row.items()}, flush=True)
    (LOG / ("time_test.json" if small else "time.json")).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
