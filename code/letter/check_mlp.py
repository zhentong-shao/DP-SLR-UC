import pickle

import numpy as np

from lib.dp import UnitDP
from lib.mlp import chain_rank, tables
from lib.system import load_system

u = load_system("case118", 24)["unit"]
G = len(u["a"])
B = np.load("log/beta_case118_24_lin.npy").astype(float)[:, 1200:]
cnt, N = tables(u, 24)
dp = UnitDP(u, 24)
print("tu", np.unique(u["tu"], return_counts=True), "chains", np.unique(N))
for kind in ("iid", "traj"):
    d = pickle.load(open(f"log/net_mlp_{kind}_case118_24_lin_s0.pkl", "rb"))
    err, base, loss = [], [], []
    for g in range(G):
        lo, hi, W, b, V, e = d["nets"][g]
        for own in (True, False):
            if own and kind == "iid":
                x = -u["a"][g] * np.random.default_rng(99 + g).uniform(0.8, 1.2, (600, 24))
            else:
                x = B[g]
            z, _, v = dp.solve(np.full(600, g), x)
            f = np.array([chain_rank(y, cnt[g], u["tu"][g], u["td"][g]) for y in z]) / (N[g] - 1)
            o = np.clip(e + (1 / (1 + np.exp(-((x - lo) / (hi - lo) @ W + b)))) @ V, 0, 1)
            if own:
                err.append(np.abs(o - f).mean())
                base.append(np.abs(f - np.median(f)).mean())
            exact = np.abs(np.rint(o * (N[g] - 1)) - np.rint(f * (N[g] - 1))) < 0.5
            if not own:
                loss.append(exact.mean())
    err, base = np.array(err), np.array(base)
    print(kind, "code error mean/median/max", err.mean().round(4), np.median(err).round(4), err.max().round(3), "| constant guess", base.mean().round(4), "| exact chain share", np.mean(loss).round(3),
          "| units with long times", err[u["tu"] >= 4].mean().round(4), "sec/unit", np.mean(d["sec"]).round(0))
    gap = (d["val"] - d["ref"]).sum(1)
    print("   share of the total loss by unit type tu<4:", (gap[u["tu"] < 4].sum() / gap.sum()).round(2), "gap% tu>=4:", (100 * gap[u["tu"] >= 4].sum() / np.abs(d["ref"][u["tu"] >= 4]).sum()).round(2))
