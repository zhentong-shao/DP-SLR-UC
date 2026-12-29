import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
LOG, OUT = HERE / "log", HERE.parents[1] / "results"
DP, RL, NN, MIP, INK = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#333333"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "lines.linewidth": 1.4,
                     "lines.markersize": 4.5, "grid.color": "#e4e4e4", "grid.linewidth": 0.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def curves(rows, name, grid):
    # Mean relative loss of the dual value. The last value is kept after a run has stopped.
    ref = {r["load"]: r["dual"] for r in rows if r["method"] == "REF"}
    out = []
    for r in rows:
        if r["method"] == name:
            k, v = np.array(r["curve"] + [[r["iters"], r["dual"]]]).T
            out.append(np.interp(grid, k, 100 * (1 - v / ref[r["load"]])))
    return np.mean(out, 0)


def main():
    time = [r for r in json.loads((LOG / "time.json").read_text()) if r["cost"] == "lin"]
    batch = json.loads((LOG / "time_batch.json").read_text())
    rows = json.loads((LOG / "slr_case2383_24_lin.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.15), constrained_layout=True)
    T = [r["T"] for r in time]
    a = ax[0]
    m = [r for r in time if "milp" in r]
    a.plot([r["T"] for r in m], [1e6 * r["milp"] for r in m], color=MIP, marker="D", label="MILP solver")
    a.plot(T, [1e6 * r["dp"] for r in time], color=DP, marker="o", label="DP")
    a.plot(T, [1e6 * r["dqn"] for r in time], color=RL, marker="s", label="DQN")
    m = [r for r in time if "mlp" in r]
    a.plot([r["T"] for r in m], [1e6 * r["mlp"] for r in m], color=NN, marker="^", label="MLP")
    a.set(xscale="log", yscale="log", xticks=T, xticklabels=T, xlabel="Number of periods $T$\n(a)", ylabel="Time per subproblem (µs)", ylim=(0.6, 1e6))
    a.minorticks_off()
    a.legend(frameon=False, loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.8)
    a = ax[1]
    for t, ls in ((24, "-"), (96, "--")):
        r = [x for x in batch if x["T"] == t]
        n = [x["n"] for x in r]
        a.plot(n, [1e6 * x["dp_par"] for x in r], color=DP, marker="o", ls=ls, label=f"DP, 18 threads, $T$={t}")
        a.plot(n, [1e6 * x["gpu"] for x in r], color=RL, marker="s", ls=ls, label=f"Network, GPU, $T$={t}")
    for x in (9, 54):
        a.axvline(x, color="#999999", lw=0.7, ls=":", zorder=0)
    a.set(xscale="log", yscale="log", xlabel="Subproblems solved at once\n(b)", ylabel="Time per subproblem (µs)", ylim=(0.3, 2e5))
    a.legend(frameon=False, loc="upper right", handlelength=2.4, labelspacing=0.25)
    a = ax[2]
    g = np.arange(1, 1501)
    for name, c, lab in (("mlp_traj_s0", NN, "MLP"), ("dqn_s0", RL, "DQN"), ("DP", DP, "DP")):
        a.plot(g, curves(rows, name, g), color=c, label=lab)
    a.set(yscale="log", xlabel="Iteration\n(c)", ylabel="Dual loss (%)", xlim=(0, 1500), ylim=(0.01, 10))
    a.legend(frameon=False, loc="upper right")
    for a in ax:
        a.grid(True, axis="y")
        a.set_axisbelow(True)
        a.tick_params(length=2.5, width=0.6)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "fig_main.pdf")
    fig.savefig(LOG / "fig_main.png", dpi=220)


if __name__ == "__main__":
    main()
