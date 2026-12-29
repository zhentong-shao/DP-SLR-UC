import pickle
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"


def compute_ptdf(fr, to, x, nb, ref=0):
    nl = len(fr)
    a = np.zeros((nl, nb))
    a[np.arange(nl), fr] = 1.0
    a[np.arange(nl), to] = -1.0
    ba = a / x[:, None]
    keep = np.arange(nb) != ref
    ptdf = np.zeros((nl, nb))
    ptdf[:, keep] = np.linalg.solve((a.T @ ba)[np.ix_(keep, keep)], ba[:, keep].T).T
    ptdf[np.abs(ptdf) < 1e-6] = 0.0
    return ptdf


def load_system(case, T=24, quad=False):
    # T is a multiple of 24. Costs, ramping limits and minimum times are given per period.
    with open(DATA / f"{case}.pkl", "rb") as f:
        d = pickle.load(f)

    def arr(k, t=float):
        return np.asarray(d[k], t)

    r = T // 24
    if T != 24 * r:
        raise ValueError("T must be a multiple of 24")
    nb = int(d["num_bus"])
    ru, rd, pmin, pmax = arr("gen_ramp_up"), arr("gen_ramp_down"), arr("gen_pmin"), arr("gen_pmax")
    a = arr("gen_cost") / r
    # Quadratic case: the marginal cost rises from 0.9a at zero output to 1.1a at the largest output.
    k2 = 0.1 * a / pmax if quad else np.zeros(len(a))
    unit = dict(bus=arr("gen_bus", int), pmin=pmin, pmax=pmax, ru=ru / r, rd=rd / r, scap=np.maximum(ru / r, pmin), dcap=np.maximum(rd / r, pmin),
                tu=arr("gen_min_up", np.int64) * r, td=arr("gen_min_down", np.int64) * r,
                a=0.9 * a if quad else a, k2=k2, nl=arr("no_load_cost") / r, su=arr("gen_startup_cost"))
    load = arr("demands")
    if r > 1:
        # Linear interpolation between hourly points. The last hour keeps its value.
        h = np.arange(T) / r
        load = np.stack([np.interp(h, np.arange(24), x) for x in load])
    ptdf = compute_ptdf(arr("line_from", int), arr("line_to", int), arr("line_reactance"), nb)
    return dict(case=case, unit=unit, ptdf=ptdf, fmax=arr("line_fmax"), load=load, G=len(ru), T=T, r=r)


def scenario(sys, k, seed=0, level=(0.90, 1.00), noise=0.05):
    # Every scenario has its own random stream, so training (seed 1) and test (seed 0) loads never overlap.
    rng = np.random.default_rng([seed, k])
    hourly = np.repeat(1.0 + rng.uniform(-0.02, 0.02, 24), sys["r"])
    nodal = 1.0 + rng.uniform(-noise, noise, len(sys["load"]))[:, None]
    return sys["load"] * rng.uniform(*level) * nodal * hourly


def _extreme(coef, hi, total):
    order = np.argsort(-coef, axis=1)
    c, room = np.take_along_axis(coef, order, axis=1), hi[order]
    before = np.cumsum(room, axis=1) - room
    x = np.clip(total[None, :, None] - before[:, None, :], 0.0, room[:, None, :])
    return np.einsum("lj,ltj->lt", c, x)


def prepare(sys, load):
    # Attach one load profile and drop line limits that no dispatch can reach.
    u = sys["unit"]
    coef, total, fd, f = sys["ptdf"][:, u["bus"]], load.sum(0), sys["ptdf"] @ load, sys["fmax"][:, None]
    keep = np.flatnonzero(((_extreme(coef, u["pmax"], total) - fd > f) | (_extreme(-coef, u["pmax"], total) + fd > f)).any(1))
    return dict(sys, load=load, total=total, rows=keep, gu=coef[keep], fd=fd[keep], f=sys["fmax"][keep])
