import time

import numpy as np
from numba import njit, prange

from lib.dp import _argmin, _move, _value

KEYS = ("a", "k2", "nl", "su", "pmin", "pmax", "ru", "rd", "scap", "dcap", "tu", "td")


def count_chains(T, tu, td):
    # cnt[t, on, l]: number of feasible on/off chains for periods t, ..., T-1 after status on with l locked periods left
    n = max(tu, td) + 1
    cnt = np.ones((T + 1, 2, n), object)
    for t in range(T - 1, 0, -1):
        for on in (0, 1):
            for l in range(n):
                stay = cnt[t + 1, on, max(l - 1, 0)]
                cnt[t, on, l] = stay if l > 0 else stay + cnt[t + 1, 1 - on, (td if on else tu) - 1]
    return cnt, cnt[1, 0, 0] + cnt[1, 1, 0]


@njit(cache=True)
def chain_rank(z, cnt, tu, td):
    # Position of a chain in lexicographic order
    T = len(z)
    r = cnt[1, 0, 0] if z[0] else 0
    on, l = z[0], 0
    for t in range(1, T):
        if l == 0:
            other = (td if on else tu) - 1
            if z[t] == 1:
                r += cnt[t + 1, 0, other] if on else cnt[t + 1, 0, 0]
            l = other if z[t] != on else 0
        else:
            l -= 1
        on = z[t]
    return r


@njit(cache=True)
def chain_of(r, cnt, tu, td, z):
    T = len(z)
    on = 0
    if r >= cnt[1, 0, 0]:
        r -= cnt[1, 0, 0]
        on = 1
    z[0], l = on, 0
    for t in range(1, T):
        if l == 0:
            other = (td if on else tu) - 1
            zero = cnt[t + 1, 0, other] if on else cnt[t + 1, 0, 0]
            new = 0
            if r >= zero:
                r -= zero
                new = 1
            l = other if new != on else 0
            on = new
        else:
            l -= 1
        z[t] = on


@njit(cache=True)
def dispatch(z, c, k2, nl, su, pmin, pmax, ru, rd, scap, dcap, p):
    # Optimal output for a fixed chain. This replaces the linear program of the reference and is faster.
    T = len(z)
    M = 2 * T + 8
    x, y, g, h = np.empty(M), np.empty(M), np.empty(M), np.empty(M)
    xn, yn, gn, hn, star = np.empty(M), np.empty(M), np.empty(M), np.empty(M), np.empty(M)
    val, t = 0.0, 0
    p[:] = 0.0
    while t < T:
        if z[t] == 0:
            t += 1
            continue
        s = t
        x[0], y[0], g[0], h[0], m = pmin, su if s > 0 else 0.0, 0.0, 0.0, 1
        top = min(pmax, scap) if s > 0 else pmax
        if top > pmin:
            x[1], y[1], g[1], h[1], m = top, y[0], 0.0, 0.0, 2
        while True:
            for i in range(m):
                y[i] += (c[t] + k2 * x[i]) * x[i] + nl
                g[i] += c[t] + 2 * k2 * x[i]
                h[i] += 2 * k2
            i, q = _argmin(x, g, h, m)
            v = _value(x, y, g, h, m, q)
            star[t] = q
            if t == T - 1 or z[t + 1] == 0:
                break
            m = _move(x, y, g, h, m, i, q, v, ru, rd, pmin, pmax, xn, yn, gn, hn)
            t += 1
        if t < T - 1 and q > dcap:
            q = dcap
            v = _value(x, y, g, h, m, q)
        val += v
        p[t] = q
        for j in range(t - 1, s - 1, -1):
            q = min(max(star[j], q - ru), q + rd)
            p[j] = q
        t += 1
    return val


@njit(cache=True, fastmath=True)
def fit(X, f, R, epochs, batch, lr, seed):
    # One hidden sigmoid layer, mean squared error, Adam, Xavier initialization
    np.random.seed(seed)
    n, d = X.shape
    a = np.sqrt(6.0 / (d + R))
    W, b, V = np.random.uniform(-a, a, (d, R)), np.zeros(R), np.random.uniform(-np.sqrt(6.0 / (R + 1)), np.sqrt(6.0 / (R + 1)), R)
    e = np.array([0.5])
    gW, gb, gV, ge = np.zeros((d, R)), np.zeros(R), np.zeros(R), np.zeros(1)
    m1, m2 = [np.zeros((d, R)), np.zeros((d, R))], [np.zeros(2 * R + 1), np.zeros(2 * R + 1)]
    hid, k, loss = np.zeros(R), 0, 0.0
    c1 = c2 = 1.0
    for ep in range(epochs):
        order = np.random.permutation(n)
        loss = 0.0
        rate = lr * (1.0 if ep < epochs // 2 else 0.1)
        for s in range(0, n - batch + 1, batch):
            gW[:], gb[:], gV[:], ge[:] = 0.0, 0.0, 0.0, 0.0
            for i in order[s: s + batch]:
                for j in range(R):
                    hid[j] = b[j]
                for q in range(d):
                    x = X[i, q]
                    for j in range(R):
                        hid[j] += x * W[q, j]
                out = e[0]
                for j in range(R):
                    hid[j] = 1.0 / (1.0 + np.exp(-hid[j]))
                    out += hid[j] * V[j]
                r = out - f[i]
                loss += r * r
                r *= 2.0 / batch
                ge[0] += r
                for j in range(R):
                    gV[j] += r * hid[j]
                    hid[j] = r * V[j] * hid[j] * (1.0 - hid[j])
                    gb[j] += hid[j]
                for q in range(d):
                    x = X[i, q]
                    for j in range(R):
                        gW[q, j] += x * hid[j]
            c1, c2 = c1 * 0.9, c2 * 0.999
            st = rate * np.sqrt(1.0 - c2) / (1.0 - c1)
            A, B = m1
            for q in range(d):
                for j in range(R):
                    A[q, j] = 0.9 * A[q, j] + 0.1 * gW[q, j]
                    B[q, j] = 0.999 * B[q, j] + 0.001 * gW[q, j] * gW[q, j]
                    W[q, j] -= st * A[q, j] / (np.sqrt(B[q, j]) + 1e-8)
            A1, B1 = m2
            for j in range(2 * R + 1):
                gr = gb[j] if j < R else (gV[j - R] if j < 2 * R else ge[0])
                A1[j] = 0.9 * A1[j] + 0.1 * gr
                B1[j] = 0.999 * B1[j] + 0.001 * gr * gr
                u = st * A1[j] / (np.sqrt(B1[j]) + 1e-8)
                if j < R:
                    b[j] -= u
                elif j < 2 * R:
                    V[j - R] -= u
                else:
                    e[0] -= u
    return W, b, V, e[0], loss / n


@njit(cache=True)
def _one(b, par, lo, hi, W, w0, V, e, cnt, N, z, p):
    a, k2, nl, su, pmin, pm, ru, rd, scap, dcap, tu, td = par
    out = e
    for j in range(len(V)):
        s = w0[j]
        for t in range(len(b)):
            s += (b[t] - lo) / (hi - lo) * W[t, j]
        out += V[j] / (1.0 + np.exp(-s))
    chain_of(int(np.rint(min(max(out, 0.0), 1.0) * (N - 1))), cnt, int(tu), int(td), z)
    return dispatch(z, a + b, k2, nl, su, pmin, pm, ru, rd, scap, dcap, p)


@njit(cache=True)
def _serial(idx, beta, par, lo, hi, W, w0, V, e, cnt, N, z, p, val):
    for n in range(len(idx)):
        g = idx[n]
        val[n] = _one(beta[n], par[g], lo[g], hi[g], W[g], w0[g], V[g], e[g], cnt[g], N[g], z[n], p[n])


@njit(cache=True, parallel=True)
def _parallel(idx, beta, par, lo, hi, W, w0, V, e, cnt, N, z, p, val):
    for n in prange(len(idx)):
        g = idx[n]
        val[n] = _one(beta[n], par[g], lo[g], hi[g], W[g], w0[g], V[g], e[g], cnt[g], N[g], z[n], p[n])


def tables(unit, T):
    # Chain counts of all units, padded to one array. They fit in 64-bit integers for T = 24.
    n = int(max(unit["tu"].max(), unit["td"].max())) + 1
    cnt, N = np.zeros((len(unit["a"]), T + 1, 2, n), np.int64), np.zeros(len(unit["a"]), np.int64)
    for g in range(len(N)):
        c, N[g] = count_chains(T, int(unit["tu"][g]), int(unit["td"][g]))
        cnt[g, :, :, : c.shape[2]] = c.astype(np.int64)
    return cnt, N


class UnitMLP:
    def __init__(self, unit, T, nets, parallel=False):
        self.par = np.stack([np.asarray(unit[k], float) for k in KEYS], 1)
        self.w = [np.ascontiguousarray(np.stack([np.asarray(n[i], float) for n in nets])) for i in range(6)]
        self.cnt, self.N = tables(unit, T)
        self.run = _parallel if parallel else _serial
        self.solve(np.arange(1), np.zeros((1, T)))

    def solve(self, idx, beta):
        z, p, val = np.zeros(beta.shape, np.int64), np.zeros(beta.shape), np.zeros(len(idx))
        self.run(idx, np.ascontiguousarray(beta, float), self.par, *self.w, self.cnt, self.N, z, p, val)
        return z, p, val


def train_unit(job):
    # Labels come from the exact DP. Settings of the reference: 12 neurons, 2000 epochs, batch 10, rate 1e-3.
    from lib.dp import UnitDP
    par, beta, seed, epochs = job
    t0 = time.perf_counter()
    u, T = {k: np.array([v]) for k, v in par.items()}, beta.shape[1]
    cnt, N = tables(u, T)
    z = UnitDP(u, T).solve(np.zeros(len(beta), np.int64), beta)[0]
    f = np.array([chain_rank(x, cnt[0], int(par["tu"]), int(par["td"])) for x in z]) / max(N[0] - 1, 1)
    lo, hi = beta.min(), beta.max()
    W, b, V, e, loss = fit((beta - lo) / (hi - lo), f, 12, epochs, 10, 1e-3, seed)
    return (lo, hi, W, b, V, e), loss, time.perf_counter() - t0
