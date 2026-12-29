import numpy as np
from numba import get_num_threads, njit, prange

# A convex value function is stored by its breakpoints. Segment i has value y[i], slope g[i] and curvature h[i] at its left end.


@njit(cache=True)
def _argmin(x, g, h, m):
    for i in range(m - 1):
        if g[i] >= 0.0:
            return i, x[i]
        w = x[i + 1] - x[i]
        if g[i] + h[i] * w > 0.0:
            return i, min(x[i] - g[i] / h[i], x[i + 1])
    return m - 1, x[m - 1]


@njit(cache=True)
def _value(x, y, g, h, m, q):
    if m == 1:
        return y[0]
    i = 0
    while i < m - 2 and x[i + 1] < q:
        i += 1
    d = q - x[i]
    return y[i] + d * (g[i] + 0.5 * h[i] * d)


@njit(cache=True)
def _move(x, y, g, h, m, i, q, v, ru, rd, lo, hi, xn, yn, gn, hn):
    # Minimum over the previous output: the left part moves by -rd, the right part by +ru, with a flat part between them.
    n = 0
    for j in range(i + 1):
        if x[j] < q:
            xn[n], yn[n], gn[n], hn[n] = x[j] - rd, y[j], g[j], h[j]
            n += 1
    xn[n], yn[n], gn[n], hn[n] = q - rd, v, 0.0, 0.0
    n += 1
    if i < m - 1:
        d = q - x[i]
        xn[n], yn[n], gn[n], hn[n] = q + ru, v, max(g[i] + h[i] * d, 0.0), h[i]
        n += 1
        for j in range(i + 1, m):
            xn[n], yn[n], gn[n], hn[n] = x[j] + ru, y[j], g[j], h[j]
            n += 1
    else:
        xn[n], yn[n], gn[n], hn[n] = q + ru, v, 0.0, 0.0
        n += 1
    # Cut the range to [lo, hi]
    a = 0
    while a < n - 1 and xn[a + 1] <= lo:
        a += 1
    m = 0
    for j in range(a, n):
        if xn[j] >= hi and m > 0:
            break
        x[m], y[m], g[m], h[m] = xn[j], yn[j], gn[j], hn[j]
        m += 1
    if x[0] < lo:
        d = lo - x[0]
        y[0] += d * (g[0] + 0.5 * h[0] * d)
        g[0] += h[0] * d
        x[0] = lo
    top = min(hi, xn[n - 1])
    if top > x[m - 1]:
        d = top - x[m - 1]
        x[m], y[m], g[m], h[m] = top, y[m - 1] + d * (g[m - 1] + 0.5 * h[m - 1] * d), 0.0, 0.0
        m += 1
    return m


@njit(cache=True)
def _above(xa, ya, ga, ha, ma, xb, yb, gb, hb, mb, tol):
    # True if function a is defined on a part of the range of b and is nowhere below b
    if xa[ma - 1] > xb[mb - 1] + 1e-9:
        return False
    if ma == 1:
        return ya[0] >= _value(xb, yb, gb, hb, mb, xa[0]) - tol
    i = j = 0
    left = xa[0]
    while True:
        while j < mb - 2 and xb[j + 1] <= left:
            j += 1
        right = min(xa[i + 1], xb[j + 1]) if mb > 1 and j < mb - 1 else xa[i + 1]
        if right <= left:
            right = xa[i + 1]
        u, w = left - xa[i], left - xb[j]
        d = ya[i] + u * (ga[i] + 0.5 * ha[i] * u) - yb[j] - w * (gb[j] + 0.5 * hb[j] * w)
        s, c, r = ga[i] + ha[i] * u - gb[j] - hb[j] * w, ha[i] - hb[j], right - left
        if d < -tol or d + r * (s + 0.5 * c * r) < -tol:
            return False
        if c > 0.0 and s < 0.0 and -s < c * r and d - 0.5 * s * s / c < -tol:
            return False
        if right >= xa[ma - 1]:
            return True
        left = right
        while i < ma - 2 and xa[i + 1] <= left:
            i += 1


@njit(cache=True)
def solve_unit(c, k2, nl, su, pmin, pmax, ru, rd, scap, dcap, tu, td, z, p, prune):
    T, inf = len(c), np.inf
    M = 2 * T + 8
    X, Y, G, H = np.empty((T, M)), np.empty((T, M)), np.empty((T, M)), np.empty((T, M))
    xn, yn, gn, hn = np.empty(M), np.empty(M), np.empty(M), np.empty(M)
    size, act = np.zeros(T, np.int64), np.empty(T, np.int64)
    best, p_last = np.full(T, inf), np.zeros(T)
    start_of, prev_of, off_of = np.full(T, -1, np.int64), np.full(T, -1, np.int64), np.full(T, -1, np.int64)
    pstar, low, seg = np.empty((T, T)), np.empty(T), np.zeros(T, np.int64)
    off, off_k, n_act, work = 0.0, -1, 0, 0
    for t in range(T):
        # Extend every kept start period by one period
        for a in range(n_act):
            s = act[a]
            size[s] = _move(X[s], Y[s], G[s], H[s], size[s], seg[s], pstar[s, t - 1], low[s], ru, rd, pmin, pmax, xn, yn, gn, hn)
        # Start the unit in period t
        head = 0.0
        if t > 0:
            j = t - 1 - td
            if j >= 0 and best[j] < off:
                off, off_k = best[j], j
            head, off_of[t] = off + su, off_k
        top = pmax if t == 0 else min(pmax, scap)
        X[t, 0], Y[t, 0], G[t, 0], H[t, 0], size[t] = pmin, head, 0.0, 0.0, 1
        if top > pmin:
            X[t, 1], Y[t, 1], G[t, 1], H[t, 1], size[t] = top, head, 0.0, 0.0, 2
        act[n_act] = t
        n_act += 1
        work += n_act
        lead = -1
        for a in range(n_act):
            s = act[a]
            for i in range(size[s]):
                x = X[s, i]
                Y[s, i] += (c[t] + k2 * x) * x + nl
                G[s, i] += c[t] + 2.0 * k2 * x
                H[s, i] += 2.0 * k2
            i, q = _argmin(X[s], G[s], H[s], size[s])
            v = _value(X[s], Y[s], G[s], H[s], size[s], q)
            pstar[s, t], low[s], seg[s] = q, v, i
            free = s == 0 or t - s + 1 >= tu
            if free and (lead < 0 or v < low[lead]):
                lead = s
            if t == T - 1 or free:
                if t < T - 1 and q > dcap:
                    q = dcap
                    v = _value(X[s], Y[s], G[s], H[s], size[s], q)
                if v < best[t]:
                    best[t], start_of[t], prev_of[t], p_last[t] = v, s, off_of[s], q
        # A start period is dropped if another one, which may already shut down, is never more expensive.
        if prune and lead >= 0:
            n = 0
            for a in range(n_act):
                s = act[a]
                if s == lead or not _above(X[s], Y[s], G[s], H[s], size[s], X[lead], Y[lead], G[lead], H[lead], size[lead], 1e-9):
                    act[n] = s
                    n += 1
            n_act = n
    z[:] = 0
    p[:] = 0.0
    val, k = 0.0, -1
    for t in range(T):
        if best[t] < val:
            val, k = best[t], t
    while k >= 0:
        s, q = start_of[k], p_last[k]
        z[k], p[k] = 1, q
        for t in range(k - 1, s - 1, -1):
            q = min(max(pstar[s, t], q - ru), q + rd)
            z[t], p[t] = 1, q
        k = prev_of[k]
    return val, work


KEYS = ("a", "k2", "nl", "su", "pmin", "pmax", "ru", "rd", "scap", "dcap", "tu", "td")


@njit(cache=True)
def _one(n, g, beta, a, k2, nl, su, pmin, pmax, ru, rd, scap, dcap, tu, td, z, p, val, work, prune):
    val[n], work[n] = solve_unit(a[g] + beta[n], k2[g], nl[g], su[g], pmin[g], pmax[g], ru[g], rd[g], scap[g], dcap[g], tu[g], td[g], z[n], p[n], prune)


@njit(cache=True)
def _serial(idx, beta, a, k2, nl, su, pmin, pmax, ru, rd, scap, dcap, tu, td, z, p, val, work, prune):
    for n in range(len(idx)):
        _one(n, idx[n], beta, a, k2, nl, su, pmin, pmax, ru, rd, scap, dcap, tu, td, z, p, val, work, prune)


@njit(cache=True, parallel=True)
def _parallel(idx, beta, a, k2, nl, su, pmin, pmax, ru, rd, scap, dcap, tu, td, z, p, val, work, prune):
    for n in prange(len(idx)):
        _one(n, idx[n], beta, a, k2, nl, su, pmin, pmax, ru, rd, scap, dcap, tu, td, z, p, val, work, prune)


class UnitDP:
    def __init__(self, unit, T, prune=True, parallel=False):
        self.arg = [unit[k] for k in KEYS]
        self.prune, self.run = prune, _parallel if parallel else _serial
        self.solve(np.arange(1), np.zeros((1, T)))

    def solve(self, idx, beta):
        n = len(idx)
        z, p, val, self.work = np.zeros(beta.shape, np.int64), np.zeros(beta.shape), np.zeros(n), np.zeros(n, np.int64)
        self.run(idx, np.ascontiguousarray(beta, float), *self.arg, z, p, val, self.work, self.prune)
        return z, p, val
