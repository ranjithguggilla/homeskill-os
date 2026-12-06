"""Render one HomeCarry episode: a labelled contact sheet (PNG) and a short GIF.

Needs an offscreen OpenGL backend (``MUJOCO_GL=egl`` or ``osmesa``). Frames are simulation
(tier S1) with the pelvis assist named in the title; nothing here is a real robot.

    MUJOCO_GL=osmesa python -m robot_learning.motion.carry_render --seed 7000000 \
        --sheet assets/mb7_carry.png --gif assets/mb7_carry.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..envs.carry import sample_scenario
from .carry_bench import spec_for
from .carry_expert import run_episode


def render(seed: int, cap: float, sheet: Path, gif: Path | None, size=(320, 400)) -> dict:
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco

    frames: list[tuple[float, str, np.ndarray]] = []
    state: dict = {}

    def cb(scene, t, phase):
        if "r" not in state:
            state["r"] = mujoco.Renderer(scene.model, *size)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0.35, 0.0, 0.65]
            cam.distance, cam.azimuth, cam.elevation = 3.0, 155.0, -32.0
            state["cam"] = cam
        k = int(round(t / 0.02))
        if k % 5 == 0:
            cam = state["cam"]
            cam.lookat[1] = float(scene.data.qpos[1])
            state["r"].update_scene(scene.data, cam)
            frames.append((t, phase, state["r"].render().copy()))

    sc = sample_scenario(seed)
    spec = spec_for(seed)
    r = run_episode(sc, spec, assist_cap=cap, on_step=cb)
    picks = []
    for ph in ("approach", "reach", "grasp", "lift", "transport", "place", "release", "stop"):
        cands = [f for f in frames if f[1] == ph]
        if cands:
            picks.append(cands[len(cands) // 2] if ph not in ("grasp", "stop") else cands[-1])
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    for ax, (t, ph, img) in zip(axes.ravel(), picks, strict=False):
        ax.imshow(img)
        ax.set_title(f"{ph}, {t:.1f} s", fontsize=9)
        ax.axis("off")
    for ax in axes.ravel()[len(picks) :]:
        ax.axis("off")
    fig.suptitle(
        f"Simulation (S1), scripted expert, pelvis assist cap {cap:g} x body weight: "
        f"{spec.destination} table, {spec.placement}, success={r.success}",
        fontsize=10,
    )
    fig.tight_layout()
    sheet.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sheet, dpi=90)
    plt.close(fig)
    if gif is not None:
        imgs = [f[2][::2, ::2] for f in frames[::2]]
        imageio.mimsave(gif, imgs, duration=0.2, loop=0)
    return {"success": r.success, "failure": r.failure, "frames": len(frames)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="robot_learning.motion.carry_render")
    ap.add_argument("--seed", type=int, default=7_000_000)
    ap.add_argument("--cap", type=float, default=0.25)
    ap.add_argument("--sheet", type=Path, default=Path("assets/mb7_carry.png"))
    ap.add_argument("--gif", type=Path, default=None)
    a = ap.parse_args(argv)
    print(render(a.seed, a.cap, a.sheet, a.gif))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
