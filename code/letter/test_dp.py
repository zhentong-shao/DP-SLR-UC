import time

import numpy as np

from lib.dp import UnitDP
from lib.milp import UnitMILP
from lib.system import load_system


def check(u, z, p, beta, val):
    c = {k: v[:, None] for k, v in u.items()}
    d, e = np.diff(z, axis=1), 1e-6
    ok = (p >= c["pmin"] * z - e).all() and (p <= c["pmax"] * z + e).all()
    ok &= (np.diff(p, axis=1) <= c["ru"] * z[:, :-1] + c["scap"] * (d == 1) + e).all()
    ok &= (-np.diff(p, axis=1) <= c["rd"] * z[:, 1:] + c["dcap"] * (d == -1) + e).all()
    for g in range(len(z)):
        for t in np.flatnonzero(d[g]) + 1:
            ok &= (z[g, t: t + int(u["tu" if z[g, t] else "td"][g])] == z[g, t]).all()
    cost = ((c["a"] + beta) * p + c["k2"] * p * p + c["nl"] * z).sum(1) + u["su"] * (d == 1).sum(1)
    return bool(ok), float(np.abs(cost - val).max())


def profiles(u, T, n, rng):
    be = (u["a"] + u["k2"] * u["pmax"] + u["nl"] / u["pmax"])[:, None]
    h = np.arange(T) * 24 / T
    s = 1 + rng.uniform(0, 0.4, (n, len(be), 1)) * np.sin((h - rng.uniform(0, 24, (n, len(be), 1))) * np.pi / 12) + rng.normal(0, 0.05, (n, len(be), T))
    return -be * s * rng.uniform(0.8, 1.2, (n, len(be), 1))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for case, T, quad, n in (("case118", 24, False, 6), ("case118", 24, True, 6), ("case118", 96, False, 1), ("case118", 96, True, 1), ("case2383", 24, False, 1), ("case2383", 24, True, 1)):
        s = load_system(case, T, quad)
        u, idx = s["unit"], np.arange(s["G"])
        full, fast = UnitDP(u, T, False), UnitDP(u, T, True)
        milp = UnitMILP(u, T)
        for b in profiles(u, T, n, rng):
            t0 = time.perf_counter()
            r1 = full.solve(idx, b)
            t1 = time.perf_counter()
            r2 = fast.solve(idx, b)
            t2 = time.perf_counter()
            v = milp.solve(idx, b)[-1]
            t3 = time.perf_counter()
            rel = lambda x: np.abs((x - v) / np.maximum(1, np.abs(v))).max()
            print(case, T, "quad" if quad else "lin", f"rel err full {rel(r1[2]):.1e} pruned {rel(r2[2]):.1e} | full-pruned {np.abs(r1[2] - r2[2]).max():.1e} | feasible,cost err {check(u, *r2[:2], b, r2[2])}",
                  f"| us/unit full {(t1 - t0) / len(idx) * 1e6:.1f} pruned {(t2 - t1) / len(idx) * 1e6:.1f} milp {(t3 - t2) / len(idx) * 1e6:.0f} | kept starts {fast.work.sum() / T / len(idx):.2f} of {full.work.sum() / T / len(idx):.1f} | on {r2[0].mean():.2f}", flush=True)
