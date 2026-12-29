import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lib.dp import UnitDP
from lib.dqn import UnitDQN
from lib.mlp import UnitMLP
from lib.recover import recover, solve_uc
from lib.slr import dual_value, slr
from lib.system import load_system, prepare, scenario

LOG = Path(__file__).resolve().parent / "log"


def solver(name, base, tag):
    if name == "DP":
        return UnitDP(base["unit"], base["T"])
    nets = pickle.loads((LOG / f"net_{name.rsplit('_s', 1)[0]}_{tag}_s{name[-1]}.pkl").read_bytes())["nets"]
    return (UnitDQN if name.startswith("dqn") else UnitMLP)(base["unit"], base["T"], nets)


def one(job):
    # One load and one method. The best bound of the SCUC is computed under the name MILP.
    case, T, cost, k, name, full_limit = job
    base = load_system(case, T, cost == "quad")
    s = prepare(base, scenario(base, k))
    row = dict(case=case, T=T, cost=cost, load=k, method=name)
    if name == "MILP":
        r = solve_uc(s, limit=full_limit)
        return dict(row, ok=r is not None, **({} if r is None else dict(cost_uc=r["cost"], bound=r["bound"], t_full=r["time"])))
    exact = UnitDP(base["unit"], T)
    if name == "REF":
        r = slr(s, exact, tol=0.0, max_iter=10000)
        return dict(row, dual=dual_value(s, r["lam"], r["mu"], exact))
    sol, tr = solver(name, base, f"{case}_{T}_{cost}"), []
    r = slr(s, sol, trace=tr)
    curve = [(i, dual_value(s, l, m, exact)) for i, l, m in tr if i <= 10 or i % 50 == 0]
    rec = recover(s, r["lam"], r["mu"], r["z"], limit=full_limit) if full_limit > 0 else None
    row.update(dual=dual_value(s, r["lam"], r["mu"], exact), iters=r["iters"], n_sub=r["n_sub"], converged=bool(r["converged"]), reject=r["reject"], curve=curve,
               imbalance=float(np.abs(s["total"] - r["p"].sum(0)).sum() / s["total"].sum()), ok=rec is not None)
    if rec is not None:
        row.update(cost_uc=rec["cost"], t_rec=rec["time"], free=rec["free"])
    return row


def main(case, T, cost, names, loads, workers=5, full_limit=600.0):
    t0 = time.perf_counter()
    jobs = [(case, T, cost, k, n, full_limit) for n in (["MILP"] if full_limit > 0 else []) + ["REF", *names] for k in range(loads)]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(one, jobs))
    (LOG / f"slr_{case}_{T}_{cost}.json").write_text(json.dumps(rows, default=lambda x: x.item()))
    get = lambda n, key: np.array([r.get(key, np.nan) for r in rows if r["method"] == n], float)
    ref = bound = get("REF", "dual")
    print(case, T, cost, f"loads {loads} limit {full_limit}")
    if full_limit > 0:
        bound = np.fmax(get("MILP", "bound"), ref)
        print(f"  MILP gap to bound % {100 * np.nanmean(get('MILP', 'cost_uc') / bound - 1):.3f} time {np.nanmean(get('MILP', 't_full')):.1f}s")
    for n in names:
        print(f"  {n:12s} dual loss % {100 * np.mean(1 - get(n, 'dual') / ref):.3f} max {100 * np.max(1 - get(n, 'dual') / ref):.3f} | iters {get(n, 'iters').mean():.0f} conv {get(n, 'converged').mean():.2f} reject {get(n, 'reject').mean():.2f} "
              f"| final gap % {100 * np.nanmean(get(n, 'cost_uc') / bound - 1):.3f} fails {int((get(n, 'ok') == 0).sum()) if full_limit > 0 else '-'} free {np.nanmean(get(n, 'free')):.0f} rec {np.nanmean(get(n, 't_rec')):.1f}s")
    print(f"  wall {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), a[3], a[4].split(","), int(a[5]), int(a[6]) if len(a) > 6 else 5, float(a[7]) if len(a) > 7 else 600.0)
