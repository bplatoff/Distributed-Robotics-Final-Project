"""Grid check at the tightest width (sigma = 0.05), requested in peer review."""
import sys
from pathlib import Path
from multiprocessing import Pool
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from capcov import experiments as ex  # noqa: E402
from capcov.runner import run_one     # noqa: E402
from capcov.simulate import SimParams  # noqa: E402

def job(a):
    c, s = a
    r = run_one(c, s, SimParams(grid_n=150)); r["check"] = "grid150_s005"; return r

if __name__ == "__main__":
    conds = [c for c in ex.e3() if abs(c["sigma"] - 0.05) < 1e-9 and c["team"] in ("2+2+4", "0+0+6")]
    with Pool(2) as p:
        rows = p.map(job, [(c, s) for c in conds for s in range(10)])
    out = Path(__file__).resolve().parents[1] / "results" / "review_checks.csv"
    df = pd.concat([pd.read_csv(out), pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(out, index=False); print(len(rows))
