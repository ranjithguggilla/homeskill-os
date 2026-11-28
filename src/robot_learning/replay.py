"""Replay one held-out episode exactly, with a trace and an optional simulation-labelled video.

    python -m robot_learning.replay --run hs_long_kl8-s0 --scenario stand --index 0
    python -m robot_learning.replay --run hs_long_kl8-s0 --scenario walk_0.5 --backend onnx \
        --video reports/step4/videos/walk.gif
    python -m robot_learning.replay --run hs_long_kl8-s0 --scenario stand --delay imu=2

Episodes are addressed by scenario and index into the held-out seed list (index 0 is seed
3,000,000 for ``stand``), so a replay is the same episode the evaluator scored. The torch backend
uses the final checkpoint; the onnx backend uses ``runs/<id>/export/policy.onnx``. ``--delay``
runs the episode through the runtime observation pipeline with whole-step delays per sensor
group. Every video frame carries a "SIMULATION" label with the scenario, time and command.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from robot_learning.common.paths import RUNS


def load_policy(run_dir: Path, backend: str):
    if backend == "onnx":
        from robot_learning.export import load_bundle

        path = run_dir / "export" / "policy.onnx"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run python -m robot_learning.export first")
        return load_bundle(path.parent)
    from robot_learning.policies.ppo import LoadedPPO

    return LoadedPPO(run_dir / "final")


def parse_delays(items: list[str]) -> dict[str, int]:
    out = {}
    for item in items:
        group, _, k = item.partition("=")
        if not k.isdigit():
            raise ValueError(f"--delay expects group=steps, got {item!r}")
        out[group] = int(k)
    return out


def label_frame(frame: np.ndarray, text: str, size: int = 256) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame).resize((size, size))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, size, 18], fill=(20, 20, 20))
    draw.text((4, 4), text, fill=(255, 210, 80))
    return np.asarray(img)


def replay(
    run_id: str,
    scenario: str,
    index: int = 0,
    backend: str = "torch",
    delays: dict[str, int] | None = None,
    compensate: bool = False,
    video: Path | None = None,
    trace: Path | None = None,
    runs_root: Path = RUNS,
    fps_stride: int = 4,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    from robot_learning.deploy.runtime import ObservationPipeline
    from robot_learning.envs.command import CONTROL_DT, CommandHumanoidEnv
    from robot_learning.evaluation.command_eval import build_scenario, scenario_seeds

    seed = scenario_seeds("heldout", scenario)[index]
    run_dir = runs_root / run_id
    policy = load_policy(run_dir, backend)
    env = CommandHumanoidEnv(mode="scenario", render_mode="rgb_array" if video else None)
    env.scenario = build_scenario(scenario, seed)
    measured, _ = env.reset(seed=seed)
    policy.reset(env, seed)
    pipe = ObservationPipeline(delays or {}, compensate)
    rows, frames = [], []
    t = 0
    fell = False
    limit = int(max_seconds / CONTROL_DT) if max_seconds else None
    while True:
        obs, _ = pipe.push(t * CONTROL_DT, measured)
        sl = pipe.slices
        obs[sl["command"]] = measured[sl["command"]]
        obs[sl["prev_action"]] = measured[sl["prev_action"]]
        cmd = env.command
        action = policy(obs, env)
        measured, reward, term, trunc, info = env.step(action)
        t += 1
        rows.append(
            {
                "t_s": round(t * CONTROL_DT, 4),
                "cmd_vx": cmd[0],
                "cmd_yaw": cmd[1],
                "vx": info["v_forward"],
                "yaw_rate": info["yaw_rate"],
                "torso_z": info["torso_z"],
                "right_foot": int(info["feet"][0]),
                "left_foot": int(info["feet"][1]),
                "reward": reward,
                "action_abs_mean": float(np.mean(np.abs(action))),
            }
        )
        if video and t % fps_stride == 0:
            state = "FELL" if term else ""
            text = (
                f"SIMULATION {scenario} #{index} t={t * CONTROL_DT:4.1f}s "
                f"cmd {cmd[0]:.1f} v {info['v_forward']:+.2f} {state}"
            )
            frames.append(label_frame(env.render(), text))
        if term:
            fell = True
        if term or trunc or (limit and t >= limit):
            break
    env.close()
    if trace:
        trace.parent.mkdir(parents=True, exist_ok=True)
        with open(trace, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if video and frames:
        import imageio.v2 as imageio

        video.parent.mkdir(parents=True, exist_ok=True)
        fps = 1.0 / (CONTROL_DT * fps_stride)
        if video.suffix == ".gif":
            imageio.mimsave(video, frames, duration=1000.0 / fps, loop=0)
        else:
            imageio.mimsave(video, frames, fps=fps)
    return {
        "run_id": run_id,
        "scenario": scenario,
        "index": index,
        "seed": seed,
        "backend": backend,
        "delays": delays or {},
        "compensate": compensate,
        "steps": t,
        "seconds": round(t * CONTROL_DT, 3),
        "fell": fell,
        "return": float(sum(r["reward"] for r in rows)),
        "video": str(video) if video else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.replay", description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--index", type=int, default=0, help="position in the held-out seed list")
    ap.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    ap.add_argument("--delay", action="append", default=[], help="group=steps, repeatable")
    ap.add_argument("--compensate", action="store_true", help="joint-position delay compensation")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--trace", type=Path)
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--runs-root", type=Path, default=RUNS)
    args = ap.parse_args(argv)
    out = replay(
        args.run,
        args.scenario,
        args.index,
        args.backend,
        parse_delays(args.delay),
        args.compensate,
        args.video,
        args.trace,
        args.runs_root,
        max_seconds=args.max_seconds,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
