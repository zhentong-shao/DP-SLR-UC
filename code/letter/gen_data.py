import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lib.dp import UnitDP
from lib.slr import slr
from lib.system import load_system, prepare, scenario

LOG = Path(__file__).resolve().parent / "log"


def one(job):
    # Aggregated prices visited by SLR with exact subproblem solutions on one training load
    case, T, quad, k, n = job
    base = load_system(case, T, quad)
    s, tr = prepare(base, scenario(base, k, seed=1)), []
    slr(s, UnitDP(base["unit"], T), trace=tr)
    rng = np.random.default_rng(k)
    pick = rng.choice(len(tr), n, replace=len(tr) < n)
    return np.stack([-tr[i][1] + s["gu"].T @ (tr[i][2][0] - tr[i][2][1]) for i in pick]).astype(np.float32), len(s["rows"])


def main(case, T, quad, n_load=60, n=30):
    # 60 loads with 30 price vectors each give 1800 subproblems per unit: 1200 for training and 600 for testing.
    with ProcessPoolExecutor(12) as ex:
        out = list(ex.map(one, [(case, T, quad, k, n) for k in range(n_load)]))
    b = np.concatenate([x for x, _ in out]).transpose(1, 0, 2)
    np.save(LOG / f"beta_{case}_{T}_{'quad' if quad else 'lin'}.npy", b)
    print(case, T, quad, b.shape, "rows", out[0][1], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] == "quad")
