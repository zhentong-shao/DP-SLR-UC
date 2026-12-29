import json
import os
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

from exp_time import batched, best, prices
from lib.dp import UnitDP
from lib.system import load_system

LOG = Path(__file__).resolve().parent / "log"


def main():
    # Time per subproblem against the number of subproblems that are solved at once
    out = []
    for T in (24, 96, 288):
        u = load_system("case118", T)["unit"]
        G, B = len(u["a"]), prices("case118", T, "lin", 600)
        idx, b = np.tile(np.arange(G), len(B)), B.reshape(-1, T)
        one, par = UnitDP(u, T), UnitDP(u, T, parallel=True)
        for n in (1, 9, 54, 327, 1136, 5000, 20000):
            i = np.random.default_rng(0).permutation(len(idx))[:n] if n >= 54 else np.arange(n)
            i, x = idx[i], b[i]
            row = dict(T=T, n=n, dp=best(lambda: one.solve(i, x), 0.5) / n, dp_par=best(lambda: par.solve(i, x), 0.5) / n, gpu=batched(T, n, "mps"))
            out.append(row)
            print({k: v if k in ("T", "n") else round(1e6 * v, 2) for k, v in row.items()}, flush=True)
    (LOG / "time_batch.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
