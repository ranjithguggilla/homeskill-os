"""The data analyst: which dynamics and sensing parameters drive falls, with tested findings.

Every finding is a claim plus the test behind it. A claim is marked ``supported`` only when its
Holm-adjusted p-value is under 0.05 and its 95% bootstrap interval excludes zero; everything else
is still reported, as "not supported", so a reader sees the whole family of tests.

Analyses (all on the analysis database from ``analyst.database``):

1. arms        randomised vs nominal-only on nominal, train-range and held-out dynamics. Episodes
               are paired (same training seed index, scenario and scenario seed, therefore the
               same robot and start state); Wilcoxon signed-rank on upright seconds.
2. one_at_a_time  for each parameter, its held-out band alone vs nominal, paired by start state;
               the effect is the change in upright seconds; Holm over the 11 parameters per arm.
3. sobol       Sobol first-order and total indices of upright seconds over the full held-out span
               (SALib, Saltelli design), per policy, averaged over seeds.
4. training    in the randomised runs' own training episodes from the last curriculum stage,
               episode length regressed on standardised parameters (OLS, HC3 errors, run fixed
               effects). Coefficients are in control steps per standard deviation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from robot_learning.physics import randomization as rz

ALPHA = 0.05


def _boot_mean_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _wilcoxon(d: np.ndarray) -> float:
    from scipy.stats import wilcoxon

    d = np.asarray(d, dtype=float)
    if len(d) < 5 or np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, zero_method="zsplit").pvalue)


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, same order as the input."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def _finding(
    fid: str,
    claim: str,
    test: str,
    effect: float,
    ci: tuple[float, float],
    p: float,
    p_adj: float,
    n: int,
    unit: str,
) -> dict[str, Any]:
    supported = bool(p_adj < ALPHA and (ci[0] > 0 or ci[1] < 0))
    return {
        "id": fid,
        "claim": claim,
        "test": test,
        "effect": float(effect),
        "unit": unit,
        "ci95": [float(ci[0]), float(ci[1])],
        "p": float(p),
        "p_holm": float(p_adj),
        "n": int(n),
        "supported": supported,
    }


def arms(con) -> dict[str, Any]:
    df = con.execute(
        "SELECT arm, seed, condition, scenario, scenario_seed, upright_s, "
        "CAST(success AS DOUBLE) AS success, CAST(fell AS DOUBLE) AS fell "
        "FROM dyn_episodes WHERE condition IN ('nominal', 'train_range', 'heldout_all')"
    ).df()
    out: dict[str, Any] = {"per_arm": {}, "findings": []}
    for (arm, cond), g in df.groupby(["arm", "condition"]):
        per_seed = g.groupby("seed")["upright_s"].mean()
        out["per_arm"].setdefault(arm, {})[cond] = {
            "episodes": int(len(g)),
            "upright_s": float(g["upright_s"].mean()),
            "upright_s_ci95": list(_boot_mean_ci(g["upright_s"].to_numpy())),
            "upright_s_per_seed": {int(k): float(v) for k, v in per_seed.items()},
            "success_rate": float(g["success"].mean()),
            "successes": int(g["success"].sum()),
            "survive_3s": float((g["upright_s"] >= 3.0).mean()),
        }
    key = ["seed", "condition", "scenario", "scenario_seed"]
    a = df[df.arm == "randomised"].set_index(key)
    b = df[df.arm == "nominal_only"].set_index(key)
    joined = a.join(b, lsuffix="_r", rsuffix="_n", how="inner")
    tests = []
    for cond in ("nominal", "train_range", "heldout_all"):
        j = joined.xs(cond, level="condition") if len(joined) else joined
        d = (j["upright_s_r"] - j["upright_s_n"]).to_numpy() if len(j) else np.array([])
        ds = (j["success_r"] - j["success_n"]).to_numpy() if len(j) else np.array([])
        tests.append((cond, d, ds))
    padj = holm([_wilcoxon(d) for _, d, _ in tests])
    for (cond, d, ds), pa in zip(tests, padj, strict=True):
        eff = float(d.mean()) if len(d) else float("nan")
        out["findings"].append(
            _finding(
                f"arms_{cond}",
                f"randomised training changes upright time on {cond} dynamics by {eff:+.2f} s "
                f"against nominal-only training",
                "paired Wilcoxon signed-rank on upright seconds, Holm over 3 conditions",
                eff,
                _boot_mean_ci(d),
                _wilcoxon(d),
                pa,
                len(d),
                "s",
            )
        )
        out.setdefault("success_points", {})[cond] = {
            "randomised_minus_nominal_only": float(100 * ds.mean()) if len(ds) else None,
            "ci95": [100 * v for v in _boot_mean_ci(ds)] if len(ds) else None,
            "pairs": int(len(ds)),
        }
    return out


def one_at_a_time(con) -> dict[str, Any]:
    df = con.execute(
        "SELECT run_id, arm, condition, scenario, scenario_seed, upright_s FROM dyn_episodes"
    ).df()
    df = df[(df.condition == "nominal") | df.condition.str.startswith("heldout_")]
    df = df[df.condition != "heldout_all"]
    out: dict[str, Any] = {}
    for arm, g in df.groupby("arm"):
        nom = g[g.condition == "nominal"].set_index(["run_id", "scenario", "scenario_seed"])
        rows = []
        for p in rz.PARAMS:
            h = g[g.condition == f"heldout_{p}"].set_index(["run_id", "scenario", "scenario_seed"])
            j = h.join(nom, lsuffix="_h", rsuffix="_n", how="inner")
            d = (j["upright_s_h"] - j["upright_s_n"]).to_numpy()
            rows.append((p, d))
        padj = holm([_wilcoxon(d) for _, d in rows])
        out[arm] = [
            _finding(
                f"oat_{arm}_{p}",
                f"moving {p} into its held-out band changes upright time by "
                f"{(d.mean() if len(d) else float('nan')):+.2f} s for the {arm} policy",
                "paired Wilcoxon signed-rank vs the same start state on nominal dynamics, "
                "Holm over 11 parameters",
                float(d.mean()) if len(d) else float("nan"),
                _boot_mean_ci(d),
                _wilcoxon(d),
                pa,
                len(d),
                "s",
            )
            for (p, d), pa in zip(rows, padj, strict=True)
        ]
        for f, (p, _) in zip(out[arm], rows, strict=True):
            f["param"] = p
    return out


def sobol(con) -> dict[str, Any]:
    from SALib.analyze import sobol as sobol_analyze

    from robot_learning.evaluation.dynamics_eval import sobol_problem

    try:
        df = con.execute(
            "SELECT run_id, arm, design_row, upright_s FROM sobol_episodes "
            "ORDER BY run_id, design_row"
        ).df()
    except duckdb.CatalogException:
        return {}
    problem = sobol_problem()
    per_arm: dict[str, list[dict[str, np.ndarray]]] = {}
    for (_run, arm), g in df.groupby(["run_id", "arm"]):
        y = g.sort_values("design_row")["upright_s"].to_numpy(dtype=float)
        if y.std() == 0 or len(y) % (problem["num_vars"] + 2):
            continue  # constant output or not a complete Saltelli design
        res = sobol_analyze.analyze(problem, y, calc_second_order=False, seed=0)
        per_arm.setdefault(arm, []).append(
            {"S1": res["S1"], "ST": res["ST"], "ST_conf": res["ST_conf"]}
        )
    out = {}
    for arm, items in per_arm.items():
        st = np.mean([i["ST"] for i in items], axis=0)
        s1 = np.mean([i["S1"] for i in items], axis=0)
        conf = np.mean([i["ST_conf"] for i in items], axis=0)
        order = np.argsort(-st)
        out[arm] = {
            "policies": len(items),
            "ranking": [
                {
                    "param": rz.PARAMS[i],
                    "ST": float(st[i]),
                    "ST_conf": float(conf[i]),
                    "S1": float(s1[i]),
                }
                for i in order
            ],
        }
    return out


def training(con) -> dict[str, Any]:
    import statsmodels.api as sm

    try:
        df = con.execute(
            "SELECT run_id, stage, length, " + ", ".join(rz.PARAMS) + " FROM train_episodes "
            "WHERE run_id LIKE 'hs_dr_kl-%' AND stage = 'rough_and_push'"
        ).df()
    except duckdb.CatalogException:
        return {}
    if len(df) < 50:
        return {"episodes": int(len(df))}
    varying = [p for p in rz.PARAMS if df[p].std() > 0]
    X = (df[varying] - df[varying].mean()) / df[varying].std()
    fe = pd.get_dummies(df["run_id"], drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([X, fe], axis=1))
    fit = sm.OLS(df["length"].astype(float), X).fit(cov_type="HC3")
    pvals = [float(fit.pvalues[p]) for p in varying]
    padj = holm(pvals)
    findings = []
    for p, pv, pa in zip(varying, pvals, padj, strict=True):
        lo, hi = fit.conf_int().loc[p]
        coef = float(fit.params[p])
        findings.append(
            _finding(
                f"train_{p}",
                f"one standard deviation more {p} changes training episode length by "
                f"{coef:+.1f} control steps",
                "OLS with HC3 errors and run fixed effects, Holm over parameters",
                coef,
                (float(lo), float(hi)),
                pv,
                pa,
                len(df),
                "steps per sd",
            )
        )
    return {
        "episodes": int(len(df)),
        "r2": float(fit.rsquared),
        "findings": findings,
        "mean_length": float(df["length"].mean()),
    }


def run_all(db_path: str | Path) -> dict[str, Any]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        result = {
            "arms": arms(con),
            "one_at_a_time": one_at_a_time(con),
            "sobol": sobol(con),
            "training": training(con),
        }
    finally:
        con.close()
    flat = list(result["arms"]["findings"])
    for items in result["one_at_a_time"].values():
        flat += items
    flat += result["training"].get("findings", [])
    result["supported"] = [f["id"] for f in flat if f["supported"]]
    result["tested"] = len(flat)
    return result


def narrative(result: dict[str, Any]) -> list[str]:
    """Plain sentences for the README and the findings report, strongest first."""
    lines = []
    oat = result["one_at_a_time"]
    for arm in ("nominal_only", "randomised"):
        sup = sorted((f for f in oat.get(arm, []) if f["supported"]), key=lambda f: f["effect"])
        if sup:
            worst = sup[0]
            lines.append(
                f"For the {arm.replace('_', '-')} policy the most damaging single change is "
                f"{worst['param']}: {worst['effect']:+.2f} s upright "
                f"[{worst['ci95'][0]:+.2f}, {worst['ci95'][1]:+.2f}], Holm p {worst['p_holm']:.3g}."
            )
        else:
            lines.append(
                f"For the {arm.replace('_', '-')} policy no single held-out parameter "
                "change has a supported effect on upright time."
            )
    for arm, s in result["sobol"].items():
        top = s["ranking"][:3]
        lines.append(
            f"Sobol total indices for the {arm.replace('_', '-')} policy rank "
            + ", ".join(f"{t['param']} ({t['ST']:.2f})" for t in top)
            + " highest."
        )
    for f in result["arms"]["findings"]:
        tag = "supported" if f["supported"] else "not supported"
        lines.append(
            f"{f['claim'][0].upper() + f['claim'][1:]} ({tag}, "
            f"[{f['ci95'][0]:+.2f}, {f['ci95'][1]:+.2f}] s, n = {f['n']})."
        )
    return lines
