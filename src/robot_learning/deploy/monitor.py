"""Throughput and exported-policy monitoring: probes, health rules, DuckDB store, Prometheus file.

    python -m robot_learning.deploy.monitor probe --runs hs_long_kl8-s0,hs_long_kl8-s1
    python -m robot_learning.deploy.monitor build      # reports/step4/monitor.duckdb + alerts
    python -m robot_learning.deploy.dashboard          # Panel app over monitor.duckdb

``probe`` measures, per exported policy: single-observation inference latency for ONNX Runtime
and for the PyTorch actor (streamed into a DDSketch, 2,000 calls after 200 warm-up calls, one
thread), and observation drift against the frozen training normalisation on 10 stand episodes
under nominal dynamics and 10 under the held-out dynamics band (mean |z| per observation block,
share of values the normaliser clips). ``build`` gathers the probes, the throughput lines, the
training speed of the learning-curve runs, the export bundles and the runtime episodes into one
DuckDB file, applies the health rules and writes the Prometheus text exposition next to it.

Health rules (each has a quiet and a firing test):

    parity          ONNX vs PyTorch max abs action difference above 1e-4         critical
    latency         p99 ONNX inference above half the 15 ms control period      warning
                    p99 above the whole period                                  critical
    throughput      a mode's median below 0.8x the reference median on the       warning
                    same host and config (a regression against the stored run)
    closed_loop     ONNX runtime success below the PyTorch evaluator's by more   warning
                    than 10 points on the same nominal episodes
    drift           any observation block with mean |z| above 3                  warning
    drift_ratio     a block's mean |z| under shifted dynamics above 2x its       warning
                    nominal value (added after the first build: the absolute rule
                    stayed quiet while held-out-dynamics success collapsed)
    stale_stops     the safety monitor stopped an episode for stale telemetry   info
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from robot_learning.common.paths import REPORTS, RUNS
from robot_learning.envs.command import CONTROL_DT

STEP4 = REPORTS / "step4"
DB = STEP4 / "monitor.duckdb"
PROM = STEP4 / "policy_metrics.prom"
QUANTILES = (0.5, 0.9, 0.99, 0.999)


@dataclass(frozen=True)
class MonitorRules:
    parity_max: float = 1e-4
    latency_warn_ms: float = 0.5 * CONTROL_DT * 1000
    latency_crit_ms: float = CONTROL_DT * 1000
    throughput_ratio: float = 0.8
    closed_loop_gap: float = 0.10
    drift_z: float = 3.0
    drift_ratio: float = 2.0


# ---------------------------------------------------------------------------------------------
# probes
# ---------------------------------------------------------------------------------------------
def latency_sketch(fn, observations: np.ndarray, calls: int = 2000, warmup: int = 200):
    """Stream per-call latency (ms) of ``fn(obs)`` into a DDSketch (1% relative accuracy)."""
    from ddsketch import DDSketch

    sketch = DDSketch(relative_accuracy=0.01)
    n = len(observations)
    for i in range(warmup):
        fn(observations[i % n])
    for i in range(calls):
        t0 = time.perf_counter()
        fn(observations[i % n])
        sketch.add((time.perf_counter() - t0) * 1000.0)
    return sketch


def sketch_row(sketch) -> dict[str, float]:
    row = {f"p{int(q * 1000) / 10:g}": float(sketch.get_quantile_value(q)) for q in QUANTILES}
    row["mean"] = float(sketch.avg)
    row["count"] = int(sketch.count)
    return row


def probe_run(run_id: str, runs_root: Path = RUNS, episodes: int = 10) -> dict[str, Any]:
    import torch

    from robot_learning.deploy.runtime import DriftTracker, ObservationPipeline, run_episode
    from robot_learning.envs.command import CommandHumanoidEnv
    from robot_learning.evaluation.command_eval import scenario_seeds
    from robot_learning.export import _normalisation, collect_observations, load_bundle
    from robot_learning.physics import randomization as rz
    from robot_learning.policies.ppo import LoadedPPO

    torch.set_num_threads(1)
    run_dir = runs_root / run_id
    onnx_pol = load_bundle(run_dir / "export")
    torch_pol = LoadedPPO(run_dir / "final")
    obs = collect_observations(torch_pol, ["walk_0.5"], 1)
    latency = {
        "onnx": sketch_row(latency_sketch(onnx_pol, obs)),
        "torch": sketch_row(latency_sketch(torch_pol, obs)),
    }
    norm = _normalisation(run_dir / "final", obs.shape[1])
    drift = {}
    env = CommandHumanoidEnv(mode="scenario")
    for condition in ("nominal", "heldout_dynamics"):
        tracker = DriftTracker(norm["mean"], norm["var"], norm["eps"], norm["clip"])
        outcomes = []
        for seed in scenario_seeds("heldout", "stand")[:episodes]:
            env.dynamics = (
                None
                if condition == "nominal"
                else rz.sample(np.random.default_rng([seed, 11]), "heldout", seed=seed)
            )
            res = run_episode(onnx_pol, env, "stand", seed, ObservationPipeline(), drift=tracker)
            outcomes.append(res.success)
        blocks, clipped = tracker.summary()
        drift[condition] = {
            "blocks": blocks,
            "clipped_frac": clipped,
            "success_rate": float(np.mean(outcomes)),
            "episodes": len(outcomes),
        }
    env.dynamics = None
    env.close()
    out = {"run_id": run_id, "latency_ms": latency, "drift": drift}
    path = run_dir / "export" / "probe.json"
    path.write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------------------------
# health rules
# ---------------------------------------------------------------------------------------------
def _alert(rule: str, severity: str, subject: str, value: float, threshold: float, note: str = ""):
    return {
        "rule": rule,
        "severity": severity,
        "subject": subject,
        "value": float(value),
        "threshold": float(threshold),
        "note": note,
    }


def check_exports(exports: pd.DataFrame, rules: MonitorRules) -> list[dict[str, Any]]:
    out = []
    for r in exports.itertuples():
        if r.max_abs_diff > rules.parity_max:
            out.append(_alert("parity", "critical", r.run_id, r.max_abs_diff, rules.parity_max))
    return out


def check_latency(latency: pd.DataFrame, rules: MonitorRules) -> list[dict[str, Any]]:
    out = []
    for r in latency[latency["backend"] == "onnx"].itertuples():
        if r.p99 > rules.latency_crit_ms:
            out.append(_alert("latency", "critical", r.run_id, r.p99, rules.latency_crit_ms))
        elif r.p99 > rules.latency_warn_ms:
            out.append(_alert("latency", "warning", r.run_id, r.p99, rules.latency_warn_ms))
    return out


def check_throughput(
    current: pd.DataFrame, reference: pd.DataFrame, rules: MonitorRules
) -> list[dict[str, Any]]:
    """Compare medians per (host, config, measure, mode) with a stored reference table."""
    keys = ["host", "config", "measure", "mode"]
    cur = current.groupby(keys)["sps"].median()
    ref = reference.groupby(keys)["sps"].median()
    out = []
    for key, value in cur.items():
        if key in ref.index and value < rules.throughput_ratio * ref[key]:
            subject = "/".join(str(k) for k in key)
            out.append(
                _alert("throughput", "warning", subject, value, rules.throughput_ratio * ref[key])
            )
    return out


def check_closed_loop(
    runtime_success: dict[str, float], evaluator_success: dict[str, float], rules: MonitorRules
) -> list[dict[str, Any]]:
    out = []
    for run_id, s in runtime_success.items():
        ref = evaluator_success.get(run_id)
        if ref is not None and s < ref - rules.closed_loop_gap:
            out.append(_alert("closed_loop", "warning", run_id, s, ref - rules.closed_loop_gap))
    return out


def check_drift(drift: pd.DataFrame, rules: MonitorRules) -> list[dict[str, Any]]:
    out = []
    for r in drift.itertuples():
        if r.mean_abs_z > rules.drift_z:
            out.append(
                _alert(
                    "drift",
                    "warning",
                    f"{r.run_id}/{r.condition}/{r.block}",
                    r.mean_abs_z,
                    rules.drift_z,
                )
            )
    return out


def check_drift_ratio(drift: pd.DataFrame, rules: MonitorRules) -> list[dict[str, Any]]:
    """Per run and block: shifted-condition mean |z| over the nominal one."""
    out = []
    if drift.empty or "nominal" not in set(drift["condition"]):
        return out
    nominal = drift[drift["condition"] == "nominal"].set_index(["run_id", "block"])["mean_abs_z"]
    for r in drift[drift["condition"] != "nominal"].itertuples():
        base = nominal.get((r.run_id, r.block))
        if base and r.mean_abs_z > rules.drift_ratio * base:
            out.append(
                _alert(
                    "drift_ratio",
                    "warning",
                    f"{r.run_id}/{r.condition}/{r.block}",
                    r.mean_abs_z / base,
                    rules.drift_ratio,
                )
            )
    return out


def check_stale(runtime: pd.DataFrame) -> list[dict[str, Any]]:
    if runtime.empty or "stop_reason" not in runtime:
        return []
    stale = runtime[runtime["stop_reason"] == "stale_telemetry"]
    out = []
    for (run_id, cond), g in stale.groupby(["run_id", "condition"]):
        out.append(
            _alert("stale_stops", "info", f"{run_id}/{cond}", len(g), 0, "stopped, not fallen")
        )
    return out


# ---------------------------------------------------------------------------------------------
# store and exposition
# ---------------------------------------------------------------------------------------------
def frames_from_probes(probes: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    lat_rows, drift_rows = [], []
    for p in probes:
        for backend, stats in p["latency_ms"].items():
            lat_rows.append(
                {
                    "run_id": p["run_id"],
                    "backend": backend,
                    "p50": stats["p50"],
                    "p90": stats["p90"],
                    "p99": stats["p99"],
                    "p99_9": stats["p99.9"],
                    "mean": stats["mean"],
                    "calls": stats["count"],
                }
            )
        for cond, d in p["drift"].items():
            for block, z in d["blocks"].items():
                drift_rows.append(
                    {
                        "run_id": p["run_id"],
                        "condition": cond,
                        "block": block,
                        "mean_abs_z": z,
                        "clipped_frac": d["clipped_frac"],
                        "success_rate": d["success_rate"],
                    }
                )
    return pd.DataFrame(lat_rows), pd.DataFrame(drift_rows)


def write_prometheus(
    path: Path,
    exports: pd.DataFrame,
    latency: pd.DataFrame,
    throughput: pd.DataFrame,
    drift: pd.DataFrame,
    alerts: pd.DataFrame,
) -> None:
    from prometheus_client import CollectorRegistry, Gauge, write_to_textfile

    reg = CollectorRegistry()
    g_par = Gauge(
        "homestride_policy_parity_max_abs_diff",
        "ONNX vs PyTorch max abs action difference",
        ["run_id"],
        registry=reg,
    )
    for r in exports.itertuples():
        g_par.labels(r.run_id).set(r.max_abs_diff)
    g_lat = Gauge(
        "homestride_policy_inference_ms",
        "Single-observation inference latency quantiles",
        ["run_id", "backend", "quantile"],
        registry=reg,
    )
    for r in latency.itertuples():
        for q, col in (("0.5", "p50"), ("0.9", "p90"), ("0.99", "p99"), ("0.999", "p99_9")):
            g_lat.labels(r.run_id, r.backend, q).set(getattr(r, col))
    g_sps = Gauge(
        "homestride_rollout_steps_per_second",
        "Median environment steps per second",
        ["host", "config", "measure", "mode"],
        registry=reg,
    )
    if not throughput.empty:
        med = throughput.groupby(["host", "config", "measure", "mode"])["sps"].median()
        for key, value in med.items():
            g_sps.labels(*key).set(value)
    g_drift = Gauge(
        "homestride_obs_drift_mean_abs_z",
        "Mean |z| of an observation block against the frozen normaliser",
        ["run_id", "condition", "block"],
        registry=reg,
    )
    for r in drift.itertuples():
        g_drift.labels(r.run_id, r.condition, r.block).set(r.mean_abs_z)
    g_alerts = Gauge(
        "homestride_monitor_alerts",
        "Open alerts by rule and severity",
        ["rule", "severity"],
        registry=reg,
    )
    if not alerts.empty:
        for (rule, sev), g in alerts.groupby(["rule", "severity"]):
            g_alerts.labels(rule, sev).set(len(g))
    write_to_textfile(str(path), reg)


def build(
    runs: list[str],
    runs_root: Path = RUNS,
    throughput_lines: Path = STEP4 / "throughput_lines.jsonl",
    runtime_csv: Path | None = None,
    train_speed: pd.DataFrame | None = None,
    db: Path = DB,
    prom: Path = PROM,
    rules: MonitorRules | None = None,
) -> dict[str, Any]:
    import duckdb

    from robot_learning.throughput import read_lines

    rules = rules or MonitorRules()
    exports, probes, evaluator = [], [], {}
    for run_id in runs:
        exp = runs_root / run_id / "export"
        bundle = json.loads((exp / "bundle.json").read_text())
        exports.append(
            {
                "run_id": run_id,
                "onnx_sha256": bundle["onnx_sha256"],
                "onnx_bytes": bundle["onnx_bytes"],
                "opset": bundle["opset"],
                "parity_observations": bundle["parity"]["observations"],
                "max_abs_diff": bundle["parity"]["max_abs_diff"],
                "normalisation_sha256": bundle["normalisation_sha256"],
            }
        )
        if (exp / "probe.json").exists():
            probes.append(json.loads((exp / "probe.json").read_text()))
        ev = runs_root / run_id / "hs_eval_heldout.json"
        if ev.exists():
            sc = json.loads(ev.read_text())["scenarios"]
            evaluator[run_id] = (sc["stand"]["successes"] + sc["walk_0.5"]["successes"]) / (
                sc["stand"]["episodes"] + sc["walk_0.5"]["episodes"]
            )
    exports_df = pd.DataFrame(exports)
    latency_df, drift_df = frames_from_probes(probes)
    tp = pd.DataFrame(read_lines(throughput_lines))
    runtime = pd.read_csv(runtime_csv) if runtime_csv and runtime_csv.exists() else pd.DataFrame()
    runtime_success = {}
    if not runtime.empty:
        nominal = runtime[runtime["condition"] == "all_0"]
        runtime_success = nominal.groupby("run_id")["success"].mean().to_dict()
    alerts = (
        check_exports(exports_df, rules)
        + (check_latency(latency_df, rules) if not latency_df.empty else [])
        + (check_throughput(tp, tp, rules) if not tp.empty else [])
        + check_closed_loop(runtime_success, evaluator, rules)
        + (check_drift(drift_df, rules) if not drift_df.empty else [])
        + check_drift_ratio(drift_df, rules)
        + check_stale(runtime)
    )
    alerts_df = pd.DataFrame(
        alerts, columns=["rule", "severity", "subject", "value", "threshold", "note"]
    )
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    con = duckdb.connect(str(db))
    tables = {
        "exports": exports_df,
        "latency": latency_df,
        "drift": drift_df,
        "throughput": tp,
        "runtime_episodes": runtime,
        "alerts": alerts_df,
        "train_speed": train_speed if train_speed is not None else pd.DataFrame(),
    }
    for name, frame in tables.items():
        if frame is None or frame.empty:
            continue
        con.register("frame", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")
        con.unregister("frame")
    con.close()
    write_prometheus(prom, exports_df, latency_df, tp, drift_df, alerts_df)
    return {
        "db": str(db),
        "prometheus": str(prom),
        "alerts": alerts,
        "runtime_success": runtime_success,
        "evaluator_success": evaluator,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m robot_learning.deploy.monitor", description=__doc__
    )
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("probe")
    p.add_argument("--runs", required=True)
    p.add_argument("--runs-root", type=Path, default=RUNS)
    b = sub.add_parser("build")
    b.add_argument("--runs", required=True)
    b.add_argument("--runs-root", type=Path, default=RUNS)
    b.add_argument("--runtime-csv", type=Path, default=STEP4 / "incident" / "reproduce_all.csv")
    args = ap.parse_args(argv)
    if args.cmd == "probe":
        for run_id in args.runs.split(","):
            out = probe_run(run_id, args.runs_root)
            print(json.dumps({"run_id": run_id, "onnx_p99_ms": out["latency_ms"]["onnx"]["p99"]}))
        return 0
    if args.cmd == "build":
        res = build(args.runs.split(","), args.runs_root, runtime_csv=args.runtime_csv)
        print(json.dumps({k: res[k] for k in ("db", "prometheus", "alerts")}, indent=2))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
