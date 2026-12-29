import time

import numpy as np

from lib import dqn, mlp
from lib.dp import UnitDP
from lib.recover import recover, solve_uc
from lib.slr import dual_value, slr
from lib.system import load_system, prepare, scenario

T = 24
base = load_system("case118", T)
u, G = base["unit"], base["G"]
B = np.load("log/beta_case118_24_lin.npy").astype(float)
par = lambda g: {k: v[g] for k, v in u.items()}
exact = UnitDP(u, T)
on = np.array([exact.solve(np.full(300, i), B[i, 1200:1500])[0].mean() for i in range(G)])
g = int(np.argmin(np.abs(on - 0.5)))
print("share of units always off", (on == 0).mean(), "always on", (on == 1).mean(), "| unit", g, "on share", on[g].round(2))
# DQN: environment, compiled rollout and exact values must agree
w, val, sec = dqn.train_unit((par(g), B[g, :1200], B[g, 1200:], 0, dict(episodes=100)))
one = {k: v[g: g + 1] for k, v in u.items()}
c = dqn.UnitDQN(one, T, [w])
ref = exact.solve(np.full(600, g), B[g, 1200:])[2]
v2 = c.solve(np.zeros(600, int), B[g, 1200:])[2]
print(f"dqn 100 episodes {sec:.1f}s gap% {100 * (val - ref).sum() / np.abs(ref).sum():.2f} compiled {100 * (v2 - ref).sum() / np.abs(ref).sum():.2f} equal {np.isclose(val, v2, rtol=1e-3, atol=1).mean():.3f} below ref {(v2 < ref - 1e-3 * np.abs(ref)).sum()}")
# MLP: rank and chain are inverse, and dispatch reproduces the DP value for the optimal chain
cnt, N = mlp.tables(u, T)
z, p, v = exact.solve(np.repeat(np.arange(G), 20), B[:, :20].reshape(-1, T))
err = bad = 0
for i, gg in enumerate(np.repeat(np.arange(G), 20)):
    a = [u[k][gg] for k in ("k2", "nl", "su", "pmin", "pmax", "ru", "rd", "scap", "dcap")]
    q, y = np.zeros(T), np.zeros(T, np.int64)
    r = mlp.chain_rank(z[i], cnt[gg], u["tu"][gg], u["td"][gg])
    mlp.chain_of(r, cnt[gg], u["tu"][gg], u["td"][gg], y)
    bad += (y != z[i]).any() or r >= N[gg]
    err = max(err, abs(mlp.dispatch(z[i], u["a"][gg] + B[gg, i % 20], *a, q) - v[i]))
print("chains min/median/max", N.min(), int(np.median(N)), N.max(), "rank errors", bad, "dispatch err", err)
net, loss, sec = mlp.train_unit((par(g), np.tile(B[g, :1200], (5, 1)), 0, 2))
t0 = time.perf_counter()
net, loss, sec = mlp.train_unit((par(g), np.tile(B[g, :1200], (5, 1)), 0, 50))
print(f"mlp 30000 steps {sec:.2f}s loss {loss:.4f}")
v3 = mlp.UnitMLP(one, T, [net]).solve(np.zeros(600, int), B[g, 1200:])[2]
print(f"mlp gap% {100 * (v3 - ref).sum() / np.abs(ref).sum():.2f}")
s = prepare(base, scenario(base, 0))
r = slr(s, exact)
full = solve_uc(s)
rec = recover(s, r["lam"], r["mu"], r["z"])
print(f"slr iters {r['iters']} time {r['time'] * 1e3:.0f} ms unit {r['t_unit'] * 1e3:.0f} ms dual {dual_value(s, r['lam'], r['mu'], exact):.0f} | full {full['cost']:.0f} bound {full['bound']:.0f} {full['time']:.1f}s | recover {rec['cost']:.0f} {rec['time']:.1f}s free {rec['free']}")
