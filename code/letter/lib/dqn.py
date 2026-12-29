import copy
import time

import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange

# Action 0 keeps the unit off or shuts it down. The others move the output by a share of the ramping limit.
MOVES = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
KEYS = ("a", "k2", "nl", "su", "pmin", "pmax", "ru", "rd", "scap", "dcap", "tu", "td")
BIG = 1e6


class Env:
    # Batch of subproblems of one unit. State: on or off, output, remaining minimum time, remaining prices (T + 3 inputs).
    def __init__(self, par, beta):
        self.n, self.T = beta.shape
        self.par, pm = par, par["pmax"]
        self.unit = par["a"] * pm * (self.T / 24)
        self.c = torch.as_tensor((par["a"] + beta) / par["a"], dtype=torch.float32)
        self.q, self.nl, self.su = par["k2"] * pm / par["a"], par["nl"] / (par["a"] * pm), par["su"] / (par["a"] * pm)
        self.lo, self.ru, self.rd, self.scap, self.dcap = (float(par[k] / pm) for k in ("pmin", "ru", "rd", "scap", "dcap"))
        self.x, self.t, self.move = torch.zeros(self.n, 3), 0, torch.tensor(MOVES, dtype=torch.float32)

    def obs(self):
        s = torch.zeros(self.n, self.T + 3)
        s[:, :3] = self.x
        s[:, 3: 3 + self.T - self.t] = self.c[:, self.t:]
        return s

    def mask(self, x):
        # True for infeasible actions
        on, p, lock = x[..., 0] > 0.5, x[..., 1], x[..., 2] > 0.5 / self.T
        m = torch.zeros(*x.shape[:-1], 1 + len(MOVES), dtype=torch.bool)
        m[..., 0] = on & (lock | (p > self.dcap + 1e-6))
        m[..., 1:] = (~on & lock)[..., None]
        return m

    def step(self, a):
        on, p, lock = self.x[:, 0] > 0.5, self.x[:, 1], self.x[:, 2]
        first, off, T = self.t == 0, a == 0, self.T
        m = self.move[(a - 1).clamp_min(0)]
        cap = 1.0 if first else min(self.scap, 1.0)
        keep = (p + torch.where(m > 0, m * self.ru, m * self.rd)).clamp(self.lo, 1.0)
        v = torch.where(off, 0.0, torch.where(on, keep, self.lo + (m + 1) / 2 * (cap - self.lo)))
        begin = ~on & ~off
        cost = (self.c[:, self.t] + self.q * v) * v + self.nl * ~off + (0.0 if first else self.su) * begin
        new = torch.where(begin, (self.par["tu"] - 1) / T, torch.where(on & off, (self.par["td"] - 1) / T, (lock - 1 / T).clamp_min(0.0)))
        self.x = torch.stack([(~off).float(), v, torch.zeros_like(new) if first else new], 1)
        self.t += 1
        return cost / (T / 24)


def build(T, h=128):
    return nn.Sequential(nn.Linear(T + 3, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1 + len(MOVES)))


@torch.no_grad()
def rollout(net, par, beta):
    env, tot = Env(par, beta), 0.0
    for _ in range(env.T):
        tot = tot + env.step((net(env.obs()) + BIG * env.mask(env.x)).argmin(1))
    return (tot * env.unit).double().numpy()


def train(par, beta, seed=0, episodes=1000, n_upd=100, batch=256, eps=0.3, n_env=8, tau=0.01):
    # Settings of the reference: 1000 episodes, 100 batches of 256, three tanh layers of 128, Adam with rate 1e-3, eps 0.3.
    # Three changes help the network: 8 parallel trajectories, a double-Q target network, and a decaying learning rate.
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    T = beta.shape[1]
    net = build(T)
    tgt = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, episodes, eta_min=1e-5)
    cap = episodes * n_env * T
    S, S2, A, C, B2 = torch.empty(cap, T + 3), torch.empty(cap, T + 3), torch.empty(cap, dtype=torch.long), torch.empty(cap), torch.empty(cap, 1 + len(MOVES))
    D, size = torch.empty(cap), 0
    P, P0 = list(net.parameters()), list(tgt.parameters())
    for _ in range(episodes):
        env = Env(par, beta[torch.randint(len(beta), (n_env,), generator=gen).numpy()])
        s, bad = env.obs(), BIG * env.mask(env.x)
        for t in range(T):
            with torch.no_grad():
                a = (net(s) + bad).argmin(1)
            u = torch.rand(n_env, 1 + len(MOVES), generator=gen) - bad
            a = torch.where(torch.rand(n_env, generator=gen) < eps, u.argmax(1), a)
            c = env.step(a)
            s2, bad2 = env.obs(), BIG * env.mask(env.x)
            i = slice(size, size + n_env)
            S[i], A[i], C[i], S2[i], B2[i], D[i] = s, a, c, s2, bad2, float(t == T - 1)
            size, s, bad = size + n_env, s2, bad2
        for _ in range(n_upd):
            i = torch.randint(size, (batch,), generator=gen)
            with torch.no_grad():
                x = S2[i]
                a2 = (net(x) + B2[i]).argmin(1, keepdim=True)
                y = C[i] + (1 - D[i]) * tgt(x).gather(1, a2)[:, 0]
            loss = nn.functional.smooth_l1_loss(net(S[i]).gather(1, A[i][:, None])[:, 0], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(P0, P, tau)
        sched.step()
    return net


def weights(net):
    return [np.ascontiguousarray(q.detach().numpy()) for q in net.parameters()]


@njit(cache=True, fastmath=True, inline="always")
def _layer(x, n, W, b, y, act):
    # W has one row per input, so the inner loop is vectorized.
    K = W.shape[1]
    for j in range(K):
        y[j] = b[j]
    for i in range(n):
        v = x[i]
        if v != 0.0:
            for j in range(K):
                y[j] += v * W[i, j]
    if act:
        for j in range(K):
            v = min(max(y[j], np.float32(-4.97)), np.float32(4.97))
            s = v * v
            y[j] = v * (np.float32(135135) + s * (np.float32(17325) + s * (np.float32(378) + s))) / (
                np.float32(135135) + s * (np.float32(62370) + s * (np.float32(3150) + s * np.float32(28))))


@njit(cache=True, fastmath=True)
def _roll(beta, par, W1, b1, W2, b2, W3, b3, W4, b4, moves, z, p):
    T, h, K = len(beta), W1.shape[1], W4.shape[1]
    a, k2, nl, su, pmin, pm, ru, rd, scap, dcap, tu, td = par
    f4 = np.float32
    x, y1, y2, y3, q = np.zeros(T + 3, f4), np.empty(h, f4), np.empty(h, f4), np.empty(h, f4), np.empty(K, f4)
    c = np.empty(T, f4)
    for t in range(T):
        c[t] = (a + beta[t]) / a
    on, v, lock, cost = False, 0.0, 0, 0.0
    for t in range(T):
        x[0], x[1], x[2] = 1.0 if on else 0.0, v / pm, lock / T
        for j in range(T - t):
            x[3 + j] = c[t + j]
        _layer(x, 3 + T - t, W1, b1, y1, True)
        _layer(y1, h, W2, b2, y2, True)
        _layer(y2, h, W3, b3, y3, True)
        _layer(y3, h, W4, b4, q, False)
        k, low = -1, np.float32(1e30)
        for j in range(K):
            bad = (on and (lock > 0 or v > dcap + 1e-6 * pm)) if j == 0 else (not on and lock > 0)
            if not bad and q[j] < low:
                k, low = j, q[j]
        if k == 0:
            lock = int(td) - 1 if on else max(lock - 1, 0)
            on, v = False, 0.0
        else:
            m = moves[k - 1]
            if on:
                v = min(max(v + (m * ru if m > 0 else m * rd), pmin), pm)
                lock = max(lock - 1, 0)
            else:
                v = pmin + (m + 1) / 2 * ((pm if t == 0 else min(scap, pm)) - pmin)
                lock = int(tu) - 1
                if t > 0:
                    cost += su
            on = True
            cost += (a + beta[t] + k2 * v) * v + nl
        if t == 0:
            lock = 0
        z[t], p[t] = 1 if on else 0, v
    return cost


@njit(cache=True)
def _serial(idx, beta, par, W1, b1, W2, b2, W3, b3, W4, b4, moves, z, p, val):
    for n in range(len(idx)):
        g = idx[n]
        val[n] = _roll(beta[n], par[g], W1[g], b1[g], W2[g], b2[g], W3[g], b3[g], W4[g], b4[g], moves, z[n], p[n])


@njit(cache=True, parallel=True)
def _parallel(idx, beta, par, W1, b1, W2, b2, W3, b3, W4, b4, moves, z, p, val):
    for n in prange(len(idx)):
        g = idx[n]
        val[n] = _roll(beta[n], par[g], W1[g], b1[g], W2[g], b2[g], W3[g], b3[g], W4[g], b4[g], moves, z[n], p[n])


class UnitDQN:
    # One network per unit. nets[g] is the parameter list of unit g.
    def __init__(self, unit, T, nets, parallel=False):
        self.par = np.stack([np.asarray(unit[k], float) for k in KEYS], 1)
        self.w = [np.ascontiguousarray(np.stack([n[i].T if n[i].ndim == 2 else n[i] for n in nets]).astype(np.float32)) for i in range(8)]
        self.run = _parallel if parallel else _serial
        self.solve(np.arange(1), np.zeros((1, T)))

    def solve(self, idx, beta):
        z, p, val = np.zeros(beta.shape, np.int64), np.zeros(beta.shape), np.zeros(len(idx))
        self.run(idx, np.ascontiguousarray(beta, float), self.par, *self.w, MOVES, z, p, val)
        return z, p, val


def train_unit(job):
    par, beta, test, seed, kw = job
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    net = train(par, beta, seed, **kw)
    return weights(net), rollout(net, par, test), time.perf_counter() - t0
