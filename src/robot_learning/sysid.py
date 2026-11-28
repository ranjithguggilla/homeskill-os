"""python -m robot_learning.sysid --cases 5

Synthetic system identification (physics/sysid.py) over several hidden parameter sets, plus the
physics timestep check. Writes reports/step3/sysid.json and reports/step3/timestep_check.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from robot_learning.common.paths import REPORTS
from robot_learning.physics import sysid as sid


def summarize(cases: list[dict]) -> dict:
    out: dict = {"params": {}, "heldout_rms": {}}
    for p in sid.ALL_PARAMS:
        errs = np.array([c["abs_error"][p] for c in cases])
        gerrs = np.array([c["grid_abs_error"][p] for c in cases])
        span = sid.BOUNDS[p][1] - sid.BOUNDS[p][0]
        out["params"][p] = {
            "mean_abs_error": float(errs.mean()),
            "max_abs_error": float(errs.max()),
            "grid_mean_abs_error": float(gerrs.mean()),
            "mean_abs_error_pct_of_range": float(100 * errs.mean() / span),
        }
    # mass, strength and damping scaled together leave the gantry dynamics almost unchanged
    # (only joint stiffness and armature break the symmetry), so their ratios are what the
    # experiments pin down; report those next to the raw errors
    ratios = {}
    for num in ("strength_scale", "damping_scale"):
        rel = [
            (c["estimate"][num] / c["estimate"]["mass_scale"])
            / (c["hidden"][num] / c["hidden"]["mass_scale"])
            - 1
            for c in cases
        ]
        ratios[f"{num}/mass_scale"] = {
            "mean_abs_rel_error": float(np.mean(np.abs(rel))),
            "max_abs_rel_error": float(np.max(np.abs(rel))),
        }
    mass_rel = [abs(c["estimate"]["mass_scale"] / c["hidden"]["mass_scale"] - 1) for c in cases]
    ratios["mass_scale"] = {
        "mean_abs_rel_error": float(np.mean(mass_rel)),
        "max_abs_rel_error": float(np.max(mass_rel)),
    }
    out["ratios"] = ratios
    models = cases[0]["heldout_rms"].keys()
    traces = cases[0]["heldout_rms"]["nominal"].keys()
    for t in traces:
        row = {m: float(np.mean([c["heldout_rms"][m][t] for c in cases])) for m in models}
        row["reduction_vs_nominal_pct"] = 100 * (1 - row["fitted"] / row["nominal"])
        row["fitted_over_true"] = row["fitted"] / row["true"]
        out["heldout_rms"][t] = row
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.sysid", description=__doc__)
    ap.add_argument("--cases", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="short traces (tests and smoke runs)")
    ap.add_argument("--out", default=str(REPORTS / "step3"))
    ap.add_argument("--skip-timestep", action="store_true")
    ap.add_argument(
        "--resummarize",
        action="store_true",
        help="recompute the summary of an existing sysid.json without refitting",
    )
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.resummarize:
        res = json.loads((out / "sysid.json").read_text())
        res["summary"] = summarize(res["cases"])
        (out / "sysid.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res["summary"]["ratios"], indent=1))
        return 0
    t0 = time.perf_counter()
    cases = []
    for c in range(1, args.cases + 1):
        cases.append(sid.identify(sid.hidden_dynamics(c), c, quick=args.quick))
        print(
            json.dumps(
                {
                    "case": c,
                    "abs_error": {k: round(v, 4) for k, v in cases[-1]["abs_error"].items()},
                }
            )
        )
    result = {
        "cases": cases,
        "summary": summarize(cases),
        "meas_noise": {"rad": sid.MEAS_NOISE_RAD, "m": sid.MEAS_NOISE_M},
        "quick": args.quick,
        "wall_time_s": time.perf_counter() - t0,
        "tier": "S0",
    }
    (out / "sysid.json").write_text(json.dumps(result, indent=2))
    if not args.skip_timestep:
        (out / "timestep_check.json").write_text(json.dumps(sid.timestep_check(), indent=2))
    print(json.dumps(result["summary"]["heldout_rms"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
