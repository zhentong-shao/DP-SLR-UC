import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from lib.milp import add_units, quiet_env


def solve_uc(sys, z_fix=None, free=None, gap=1e-3, limit=120.0, threads=3):
    # Full problem, or a restricted one in which only the units in free may change their schedules.
    # Violated line limits are first added on the LP relaxation and then between the MILP rounds.
    G, T, u, t0 = sys["G"], sys["T"], sys["unit"], time.perf_counter()
    m = gp.Model(env=quiet_env())
    m.Params.MIPGap, m.Params.Threads = gap, threads
    z, p, cost = add_units(m, u, np.arange(G), T)
    if z_fix is not None:
        for g in np.setdiff1d(np.arange(G), free):
            z[g].LB, z[g].UB = z_fix[g], z_fix[g]
        z.Start = z_fix
    m.addConstr(p.sum(0) == sys["total"])
    m.setObjective(cost + (u["a"][:, None] * p).sum())
    gu, up, dn = sys["gu"], sys["f"][:, None] + sys["fd"], -sys["f"][:, None] + sys["fd"]
    have = np.zeros((2, *sys["fd"].shape), bool)

    def left():
        return limit - (time.perf_counter() - t0)

    def cut():
        # Add violated limits and return their number
        flow = gu @ np.asarray(p.X)
        bad = np.stack([flow > up + 1e-4, flow < dn - 1e-4]) & ~have
        have[:] |= bad
        for l, t in np.argwhere(bad[0]):
            m.addConstr(gu[l] @ p[:, t] <= up[l, t])
        for l, t in np.argwhere(bad[1]):
            m.addConstr(gu[l] @ p[:, t] >= dn[l, t])
        return int(bad.sum())

    m.update()
    binary = [v for v in m.getVars() if v.VType == GRB.BINARY]
    m.setAttr("VType", binary, [GRB.CONTINUOUS] * len(binary))
    while True:
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            return None
        if cut() == 0:
            break
    m.setAttr("VType", binary, [GRB.BINARY] * len(binary))
    n_round, bound = 0, -np.inf
    while True:
        # Half of the remaining time is kept for later rounds.
        m.Params.TimeLimit = max(left() / 2, 5.0)
        m.optimize()
        n_round += 1
        if m.SolCount == 0:
            return None
        bound = max(bound, m.ObjBound)
        val, sol = m.ObjVal, np.round(z.X)
        if cut() == 0:
            break
        if left() < 5.0:
            # Out of time: keep the schedule and only repair the dispatch.
            z.LB, z.UB = sol, sol
            while True:
                m.optimize()
                if m.SolCount == 0:
                    return None
                val = m.ObjVal
                if cut() == 0:
                    break
            break
    return dict(cost=val, bound=bound, time=time.perf_counter() - t0, z=sol.astype(int), rounds=n_round)


def recover(sys, lam, mu, z, share=0.3, limit=120.0, **kw):
    # The same rule serves every method. The units whose average price is closest to their average full-load cost are freed.
    # The number of free units is doubled when no feasible schedule is found.
    u, t0 = sys["unit"], time.perf_counter()
    price = (lam - sys["gu"].T @ (mu[0] - mu[1])).mean(1)
    full = u["a"] + u["k2"] * u["pmax"] + u["nl"] / u["pmax"]
    order = np.argsort(np.abs(price - full) / full)
    n = int(np.ceil(share * sys["G"]))
    while True:
        r = solve_uc(sys, z, order[:n], limit=max(limit - (time.perf_counter() - t0), 10.0), **kw)
        if r is not None or n >= sys["G"]:
            break
        n = min(2 * n, sys["G"])
    return None if r is None else dict(r, time=time.perf_counter() - t0, free=n)
