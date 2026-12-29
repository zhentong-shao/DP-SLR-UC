import gurobipy as gp
import numpy as np
from gurobipy import GRB

_env = None


def quiet_env():
    global _env
    if _env is None:
        _env = gp.Env(params={"OutputFlag": 0})
    return _env


def add_units(m, u, idx, T, z_fix=None):
    # Variables and constraints of the units in idx. The initial state is free.
    G = len(idx)
    z, v, w = (m.addMVar((G, T), vtype=GRB.BINARY) for _ in range(3))
    p = m.addMVar((G, T))

    def c(k):
        return u[k][idx][:, None]

    m.addConstr(v[:, 0] == 0)
    m.addConstr(w[:, 0] == 0)
    m.addConstr(p >= c("pmin") * z)
    m.addConstr(p <= c("pmax") * z)
    m.addConstr(z[:, 1:] - z[:, :-1] == v[:, 1:] - w[:, 1:])
    m.addConstr(p[:, 1:] - p[:, :-1] <= c("ru") * z[:, :-1] + c("scap") * v[:, 1:])
    m.addConstr(p[:, :-1] - p[:, 1:] <= c("rd") * z[:, 1:] + c("dcap") * w[:, 1:])
    for n, g in enumerate(idx):
        for t in range(1, T):
            m.addConstr(v[n, max(1, t - u["tu"][g] + 1): t + 1].sum() <= z[n, t])
            m.addConstr(w[n, max(1, t - u["td"][g] + 1): t + 1].sum() <= 1 - z[n, t])
    cost = (c("nl") * z).sum() + (c("su") * v).sum()
    if (u["k2"][idx] > 0).any():
        cost = cost + (c("k2") * p * p).sum()
    return z, p, cost


class UnitMILP:
    # One persistent model per unit. Only the objective changes between calls.
    def __init__(self, unit, T, gap=0.0, threads=1):
        self.u, self.m = unit, []
        for g in range(len(unit["a"])):
            m = gp.Model(env=quiet_env())
            m.Params.MIPGap, m.Params.Threads = gap, threads
            self.m.append((m, *add_units(m, unit, np.array([g]), T)))

    def solve(self, idx, beta):
        z, p, val = np.zeros(beta.shape, np.int64), np.zeros(beta.shape), np.zeros(len(idx))
        for n, g in enumerate(idx):
            m, zv, pv, cost = self.m[g]
            m.setObjective(cost + (self.u["a"][g] + beta[n]) @ pv[0])
            m.optimize()
            z[n], p[n], val[n] = np.round(zv.X[0]), pv.X[0], m.ObjVal
        return z, p, val
