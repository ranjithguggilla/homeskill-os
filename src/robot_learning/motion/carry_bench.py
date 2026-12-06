"""Step-seven experiments on HomeCarry: expert assist sweep, held-out band, ablations,
G1 stand and walk gate readings, and demonstration recording.

    python -m robot_learning.motion.carry_bench dev        # 10 dev scenarios x 6 caps
    python -m robot_learning.motion.carry_bench nominal    # 50 nominal scenarios x 6 caps
    python -m robot_learning.motion.carry_bench heldout    # 50 held-out scenarios x 2 caps
    python -m robot_learning.motion.carry_bench ablations --n 30  # first 30 nominal, paired
    python -m robot_learning.motion.carry_bench gates      # stand and walk, 5 x 30 episodes
    python -m robot_learning.motion.carry_bench demos      # 60 recorded train episodes

Each writes one JSON line per episode under ``runs/step7/`` (gitignored); ``report_step7``
summarises them. Seeds: dev 7,100,000+, nominal 7,000,000+, held-out 7,200,000+, demos (train)
7,300,000+, gate scenarios 7,400,000+. Evaluation seeds are never used for tuning.

Decision rule for the evaluation assist cap, written before the nominal runs: the smallest cap
in the sweep whose dev success is at least 90%, so the expert's labels come from the least help
that still works. The task spec of scenario ``s`` cycles destination (s mod 2) and placement
(s div 2 mod 2), so all four combinations appear equally often.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..envs.carry import sample_scenario
from .carry_expert import (
    ExpertConfig,
    Recorder,
    Sensing,
    TaskSpec,
    run_episode,
    run_locomotion,
)

OUT = Path("runs/step7")
CAPS = (1.0, 0.5, 0.25, 0.15, 0.1, 0.0)
SEED = {"dev": 7_100_000, "nominal": 7_000_000, "heldout": 7_200_000, "train": 7_300_000}
GATE_SEED = 7_400_000
DEV_RULE_SUCCESS = 0.9


def spec_for(seed: int) -> TaskSpec:
    return TaskSpec(
        destination=("left", "right")[seed % 2], placement=("front", "centre")[(seed // 2) % 2]
    )


VARIANTS = {
    "expert": {},
    "no_target_ramp": {"ramp": False},
    "no_level_hold": {"cfg": {"level_ki": 0.0}},
    "fixed_squeeze": {"cfg": {"grip_ki": 0.0, "squeeze": 0.012}},
    "no_place_correction": {"cfg": {"place_correction": False}},
    "sensing_off": {"sensing": "off"},
    "weld_debug": {"weld": True},
}


# Step-eight expert fixes (retreat lift, level ramp-out, box contact priority) are off for every
# step-seven command so those runs reproduce; ``carried`` runs the fixed expert.
STEP7 = {"cfg": {"retreat_lift": False}, "box_priority": False}
CARRIED = {
    "fixed": {},
    "retreat_only": {"box_priority": False},
}


def _job(args: tuple) -> dict:
    split, seed, cap, variant = args[:4]
    settings = args[4] if len(args) > 4 else STEP7
    v = VARIANTS[variant]
    cfg = replace(ExpertConfig(), **settings.get("cfg", {}), **v.get("cfg", {}))
    sensing = Sensing.off() if v.get("sensing") == "off" else Sensing()
    band = "heldout" if split == "heldout" else split
    r = run_episode(
        sample_scenario(seed, band),
        spec_for(seed),
        assist_cap=cap,
        weld=v.get("weld", False),
        ramp=v.get("ramp", True),
        cfg=cfg,
        sensing=sensing,
        variant=variant,
        box_priority=settings.get("box_priority", True),
    )
    d = r.to_dict()
    d["split"] = split
    return d


def _write(name: str, rows: list[dict]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _pool(jobs, fn=_job, procs: int | None = None) -> list:
    procs = procs or int(os.environ.get("HOMESKILL_PROCS", "2"))
    with Pool(procs) as p:
        return p.map(fn, jobs, chunksize=1)


def run_sweep(split: str, n: int, caps=CAPS, variant: str = "expert") -> list[dict]:
    jobs = [(split, SEED[split] + i, c, variant) for c in caps for i in range(n)]
    return _pool(jobs)


def run_carried(split: str, n: int, cap: float, setting: str) -> list[dict]:
    """Step eight: the fixed expert (or one fix alone) on the same seeds as step seven."""
    jobs = [(split, SEED[split] + i, cap, "expert", CARRIED[setting]) for i in range(n)]
    rows = _pool(jobs)
    for r in rows:
        r["setting"] = setting
    return rows


def choose_cap(dev_rows: list[dict]) -> float:
    """Smallest cap whose dev success is at least ``DEV_RULE_SUCCESS``."""
    ok = []
    for c in sorted({r["assist_cap"] for r in dev_rows}):
        rows = [r for r in dev_rows if r["assist_cap"] == c]
        if rows and np.mean([r["success"] for r in rows]) >= DEV_RULE_SUCCESS:
            ok.append(c)
    if not ok:
        raise RuntimeError("no assist cap reaches the dev rule")
    return min(ok)


def _gate_job(args: tuple) -> dict:
    kind, group, i, cap = args
    seed = GATE_SEED + i
    return run_locomotion(
        sample_scenario(seed), kind, assist_cap=cap, sensing_seed=1000 * group + i
    ) | {"group": group}


def run_gates(groups: int = 5, per: int = 30) -> list[dict]:
    jobs = [("stand", g, i, 0.0) for g in range(groups) for i in range(per)]
    jobs += [("walk", g, i, 0.0) for g in range(groups) for i in range(per)]
    jobs += [("walk", g, i, 0.25) for g in range(groups) for i in range(per)]
    return _pool(jobs, _gate_job)


def _demo_job(args: tuple) -> dict:
    seed, cap, out_dir = args
    from ..data_engine.demos import save_demo

    rec = Recorder()
    sc = sample_scenario(seed, "nominal")
    spec = spec_for(seed)
    r = run_episode(
        sc,
        spec,
        assist_cap=cap,
        record=rec,
        cfg=replace(ExpertConfig(), **STEP7["cfg"]),
        box_priority=False,
    )
    path = save_demo(Path(out_dir) / f"demo_{seed}.h5", rec, sc, spec, r)
    return r.to_dict() | {"path": str(path)}


def run_demos(n: int, cap: float) -> list[dict]:
    out_dir = OUT / "demos"
    out_dir.mkdir(parents=True, exist_ok=True)
    return _pool([(SEED["train"] + i, cap, str(out_dir)) for i in range(n)], _demo_job)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="robot_learning.motion.carry_bench")
    ap.add_argument(
        "what", choices=["dev", "nominal", "heldout", "ablations", "gates", "demos", "carried"]
    )
    ap.add_argument("--split", default="nominal")
    ap.add_argument("--setting", default="fixed", choices=sorted(CARRIED))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--cap", type=float, default=None)
    a = ap.parse_args(argv)
    if a.what == "dev":
        rows = run_sweep("dev", a.n or 10)
        _write("dev_sweep", rows)
        print(json.dumps({"chosen_cap": choose_cap(rows)}))
    elif a.what == "nominal":
        _write("nominal_sweep", run_sweep("nominal", a.n or 50))
    elif a.what == "heldout":
        cap = a.cap if a.cap is not None else _chosen_cap()
        _write("heldout", run_sweep("heldout", a.n or 50, caps=sorted({1.0, cap})))
    elif a.what == "ablations":
        cap = a.cap if a.cap is not None else _chosen_cap()
        rows = []
        for v in VARIANTS:
            if v != "expert":
                rows += run_sweep("nominal", a.n or 50, caps=(cap,), variant=v)
        _write("ablations", rows)
    elif a.what == "gates":
        _write("gates", run_gates(per=a.n or 30))
    elif a.what == "carried":
        cap = a.cap if a.cap is not None else _chosen_cap()
        rows = run_carried(a.split, a.n or 50, cap, a.setting)
        out = Path("runs/step8")
        out.mkdir(parents=True, exist_ok=True)
        name = f"carried_{a.split}_{a.setting}.jsonl"
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif a.what == "demos":
        cap = a.cap if a.cap is not None else _chosen_cap()
        _write("demos", run_demos(a.n or 60, cap))
    return 0


def _chosen_cap() -> float:
    rows = [json.loads(x) for x in (OUT / "dev_sweep.jsonl").read_text().splitlines()]
    return choose_cap(rows)


if __name__ == "__main__":
    raise SystemExit(main())
