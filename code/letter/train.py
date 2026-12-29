import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lib import dqn, mlp
from lib.dp import UnitDP
from lib.system import load_system

LOG = Path(__file__).resolve().parent / "log"


def mlp_job(par, beta, g, kind):
    # iid: independent prices within 20% of the fuel cost, as in the reference. traj: prices visited by SLR with 2% noise.
    rng = np.random.default_rng(g)
    if kind == "iid":
        b = -par["a"] * rng.uniform(0.8, 1.2, (50000, beta.shape[1]))
    elif kind == "avg":
        # As iid, but centred on the average full-load cost, so that both on and off chains are optimal in the data.
        b = -(par["a"] + par["k2"] * par["pmax"] + par["nl"] / par["pmax"]) * rng.uniform(0.8, 1.2, (50000, beta.shape[1]))
    else:
        b = beta[rng.integers(len(beta), size=50000)] * (1 + 0.02 * rng.standard_normal((50000, 1)) + 0.005 * rng.standard_normal((50000, beta.shape[1])))
    return par, b, g, 2000


def main(kind, case, T, cost, seed=0, workers=15):
    tag, t0 = f"{case}_{T}_{cost}", time.perf_counter()
    u = load_system(case, T, cost == "quad")["unit"]
    B, G = np.load(LOG / f"beta_{tag}.npy").astype(float), len(u["a"])
    pars = [{k: v[g] for k, v in u.items()} for g in range(G)]
    ref = np.stack([UnitDP(u, T).solve(np.full(600, g), B[g, 1200:])[2] for g in range(G)])
    with ProcessPoolExecutor(workers) as ex:
        if kind == "dqn":
            out = list(ex.map(dqn.train_unit, [(pars[g], B[g, :1200], B[g, 1200:], seed, {}) for g in range(G)]))
            nets, sec, val = [o[0] for o in out], [o[2] for o in out], np.stack([o[1] for o in out])
        else:
            out = list(ex.map(mlp.train_unit, (mlp_job(pars[g], B[g, :1200], g, kind[4:]) for g in range(G))))
            nets, sec = [o[0] for o in out], [o[2] for o in out]
            s = mlp.UnitMLP(u, T, nets)
            val = np.stack([s.solve(np.full(600, g), B[g, 1200:])[2] for g in range(G)])
    (LOG / f"net_{kind}_{tag}_s{seed}.pkl").write_bytes(pickle.dumps(dict(nets=nets, sec=sec, val=val, ref=ref)))
    gap, act = (val - ref).sum(1), np.abs(ref).mean(1) > 1
    each = 100 * gap[act] / np.abs(ref[act]).sum(1)
    print(kind, tag, f"s{seed} gap% total {100 * gap.sum() / np.abs(ref).sum():.3f} | per active unit mean {each.mean():.2f} median {np.median(each):.2f} max {each.max():.1f} | below ref {(val < ref - 1e-3 * np.abs(ref) - 1).sum()} "
          f"| train s/unit {np.mean(sec):.0f} | wall {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
