import time

import numpy as np


def initial_price(sys):
    u = sys["unit"]
    m = u["a"] + u["k2"] * u["pmax"]
    order = np.argsort(m, kind="stable")
    k = np.searchsorted(np.cumsum(u["pmax"][order]), sys["total"])
    return m[order][np.minimum(k, sys["G"] - 1)]


def unit_cost(u, idx, z, p):
    return u["a"][idx] * p.sum(1) + u["k2"][idx] * (p * p).sum(1) + u["nl"][idx] * z.sum(1) + u["su"][idx] * (np.diff(z, axis=1) == 1).sum(1)


def slr(sys, units, n_group=6, tol=1e-3, max_iter=3000, M=20.0, r=0.1, trace=None):
    # Surrogate Lagrangian relaxation. One group of units is solved in each iteration.
    # Stop when the multipliers change by less than tol after every group has been updated once.
    G, T, R, u = sys["G"], sys["T"], len(sys["rows"]), sys["unit"]
    gu, fd, f = sys["gu"], sys["fd"], sys["f"][:, None]
    order = np.argsort(u["a"], kind="stable")
    groups = [np.sort(order[i::n_group]) for i in range(n_group)]
    lam, mu = initial_price(sys), np.zeros((2, R, T))
    t0, t_unit, n_bad, n_all = time.perf_counter(), 0.0, 0, 0

    def price(gam):
        return -lam + gam.T @ (mu[0] - mu[1])

    every = np.arange(G)
    ts = time.perf_counter()
    z, p, _ = units.solve(every, price(gu))
    t_unit += time.perf_counter() - ts
    fu = unit_cost(u, every, z, p)
    step = norm = None
    lam_old, mu_old, move, done = lam.copy(), mu.copy(), np.inf, False
    for k in range(1, max_iter + 1):
        flow = gu @ p - fd
        g0 = sys["total"] - p.sum(0)
        g1 = np.stack([flow - f, -flow - f])
        g1 = np.where((g1 > 0) | (mu > 0), g1, 0.0)
        new = np.sqrt((g0 ** 2).sum() + (g1 ** 2).sum())
        if new < 1e-9:
            done = True
            break
        if step is None:
            step = 0.05 * np.abs(lam).mean() * np.sqrt(T) / new
        else:
            step *= (1.0 - 1.0 / (M * k ** (1.0 - 1.0 / k ** r))) * norm / new
        norm = new
        lam = lam + step * g0
        mu = np.maximum(mu + step * g1, 0.0)
        idx = groups[k % n_group]
        b = price(gu[:, idx])
        ts = time.perf_counter()
        z1, p1, _ = units.solve(idx, b)
        t_unit += time.perf_counter() - ts
        # Surrogate optimality: a schedule is accepted only if it is not worse than the old one at the new prices.
        f1 = unit_cost(u, idx, z1, p1)
        old = fu[idx] + (b * p[idx]).sum(1)
        good = f1 + (b * p1).sum(1) <= old + 1e-6 * (1.0 + np.abs(old))
        g = idx[good]
        z[g], p[g], fu[g] = z1[good], p1[good], f1[good]
        n_bad, n_all = n_bad + (~good).sum(), n_all + len(idx)
        if trace is not None and (k <= 10 or k % 10 == 0):
            trace.append((k, lam.copy(), mu.copy()))
        if k % n_group == 0:
            move = np.sqrt((((lam - lam_old) ** 2).sum() + ((mu - mu_old) ** 2).sum()) / ((lam ** 2).sum() + (mu ** 2).sum()))
            if move < tol:
                done = True
                break
            lam_old, mu_old = lam.copy(), mu.copy()
    return dict(lam=lam, mu=mu, z=z, p=p, iters=k, converged=done, time=time.perf_counter() - t0, t_unit=t_unit, n_sub=n_all + G, reject=float(n_bad / max(n_all, 1)))


def dual_value(sys, lam, mu, exact):
    d = mu[0] - mu[1]
    v = exact.solve(np.arange(sys["G"]), -lam + sys["gu"].T @ d)[2].sum()
    return float(v + lam @ sys["total"] - (d * sys["fd"]).sum() - (mu.sum(0) * sys["f"][:, None]).sum())
