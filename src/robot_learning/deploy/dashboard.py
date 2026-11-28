"""Throughput and exported-policy dashboard over reports/step4/monitor.duckdb.

    python -m robot_learning.deploy.dashboard --db reports/step4/monitor.duckdb --port 5007
    python -m robot_learning.deploy.dashboard --png assets/hs4_monitor.png   # static snapshot

``monitor_frames`` does the querying and is unit-tested; ``build_app`` lays the frames out with
Panel; ``snapshot`` draws the same four views with Matplotlib for the README.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from robot_learning.deploy.monitor import DB

TABLES = ("exports", "latency", "drift", "throughput", "runtime_episodes", "alerts", "train_speed")


def monitor_frames(db: str | Path = DB) -> dict[str, pd.DataFrame]:
    import duckdb

    con = duckdb.connect(str(db), read_only=True)
    try:
        present = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        frames = {
            t: con.execute(f"SELECT * FROM {t}").df() if t in present else pd.DataFrame()
            for t in TABLES
        }
    finally:
        con.close()
    tp = frames["throughput"]
    if not tp.empty:
        frames["throughput_summary"] = (
            tp.groupby(["host", "config", "measure", "mode"])["sps"]
            .agg(["median", "min", "max", "count"])
            .reset_index()
        )
    else:
        frames["throughput_summary"] = pd.DataFrame()
    rt = frames["runtime_episodes"]
    if not rt.empty:
        frames["runtime_summary"] = (
            rt.groupby("condition")
            .agg(
                episodes=("success", "size"),
                success=("success", "mean"),
                falls=("fell", "sum"),
                stops=("stop_reason", lambda s: int(s.notna().sum())),
            )
            .reset_index()
        )
    else:
        frames["runtime_summary"] = pd.DataFrame()
    return frames


def snapshot(frames: dict[str, pd.DataFrame], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    ts = frames["throughput_summary"]
    ax = axes[0, 0]
    if not ts.empty:
        order = ["sequential", "dummy1", "dummy4", "dummy8", "subproc4", "subproc8"]
        sub = ts[(ts["measure"] == "ppo") & (ts["config"] == "hs_unified_kl")]
        sub = sub.set_index("mode").reindex([m for m in order if m in set(sub["mode"])])
        sub = sub.reset_index()
        ax.bar(sub["mode"], sub["median"], color="#2f6db5")
        ax.tick_params(axis="x", rotation=20)
    ax.set_title("PPO steps/s by rollout mode (aarch64 VM, median)")
    ax = axes[0, 1]
    lat = frames["latency"]
    if not lat.empty:
        piv = lat.pivot(index="run_id", columns="backend", values="p99")
        piv.index = [i.replace("hs_long_kl8-", "") for i in piv.index]
        piv.plot.bar(ax=ax, color=["#d9822b", "#8a8a8a"], rot=0)
        ax.set_yscale("log")
    ax.axhline(7.5, color="#b83b3b", lw=0.8, ls=":")
    ax.set_title("p99 inference latency [ms] (warning line: 7.5 ms)")
    ax = axes[1, 0]
    dr = frames["drift"]
    if not dr.empty:
        piv = dr.groupby(["block", "condition"])["mean_abs_z"].mean().unstack()
        piv.plot.barh(ax=ax, color=["#d9822b", "#2f6db5"])
    ax.axvline(3.0, color="#b83b3b", lw=0.8, ls=":")
    ax.set_title("Observation drift: mean |z| vs frozen normaliser")
    ax = axes[1, 1]
    rs = frames["runtime_summary"]
    if not rs.empty:
        rs = rs.sort_values("condition")
        ax.bar(rs["condition"], 100 * rs["success"], color="#3a9a5b")
        ax.tick_params(axis="x", rotation=60, labelsize=7)
    ax.set_title("Runtime success under injected sensor delay [%]")
    al = frames["alerts"]
    n = 0 if al.empty else len(al)
    fig.suptitle(f"HomeStride exported-policy monitor, {n} open alerts", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build_app(db: str | Path = DB):  # pragma: no cover - layout only
    import panel as pn

    frames = monitor_frames(db)
    pn.extension("tabulator")
    tabs = pn.Tabs(
        ("Alerts", pn.widgets.Tabulator(frames["alerts"], disabled=True)),
        ("Throughput", pn.widgets.Tabulator(frames["throughput_summary"], disabled=True)),
        ("Exports", pn.widgets.Tabulator(frames["exports"], disabled=True)),
        ("Latency", pn.widgets.Tabulator(frames["latency"], disabled=True)),
        ("Drift", pn.widgets.Tabulator(frames["drift"], disabled=True)),
        ("Runtime", pn.widgets.Tabulator(frames["runtime_summary"], disabled=True)),
        ("Training speed", pn.widgets.Tabulator(frames["train_speed"], disabled=True)),
    )
    return pn.Column("# HomeStride exported-policy monitor", tabs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.deploy.dashboard")
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--port", type=int, default=5007)
    ap.add_argument("--png", type=Path, help="write a static snapshot instead of serving")
    args = ap.parse_args(argv)
    if args.png:
        snapshot(monitor_frames(args.db), args.png)
        print(args.png)
        return 0
    import panel as pn  # pragma: no cover

    pn.serve(build_app(args.db), port=args.port, show=False, title="HomeStride export monitor")
    return 0  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
