"""Skeleton drawings: bodies as joints, parent-child links as bones, task frames as axes.

python -m robot_learning.motion.skeleton --out assets/mb5_skeleton.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from pytransform3d.transformations import plot_transform, transform_from  # noqa: E402

from .asset import TASK_FRAMES, load_model  # noqa: E402


def bones(model: mujoco.MjModel, data: mujoco.MjData) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for b in range(2, model.nbody):
        p = model.body_parentid[b]
        out.append((data.xpos[p].copy(), data.xpos[b].copy()))
    return out


def draw(ax, model, qpos, title: str, elev: float, azim: float, targets=None, frames=True):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    for a, b in bones(model, data):
        ax.plot(*np.stack([a, b]).T, color="#4a5568", lw=2)
    ax.scatter(*data.xpos[1:].T, s=8, color="#1a202c")
    if frames:
        for name in TASK_FRAMES:
            s = model.site(name).id
            a2b = transform_from(data.site_xmat[s].reshape(3, 3), data.site_xpos[s])
            plot_transform(ax, A2B=a2b, s=0.07, lw=1.2)
    if targets:
        for t in targets:
            ax.scatter(*t.pos, s=50, facecolors="none", edgecolors="#d53f8c", lw=1.5)
    ax.set_title(title, fontsize=9)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 2))
    ax.set_xlim(-0.4, 0.4)
    ax.set_ylim(-0.4, 0.4)
    ax.set_zlim(0.0, 1.6)
    ax.set_xlabel("x (m)", fontsize=7)
    ax.set_ylabel("y (m)", fontsize=7)
    ax.set_zlabel("z (m)", fontsize=7)
    ax.tick_params(labelsize=6)


def figure(out: Path, variant: str = "g1") -> Path:
    from . import ik as IK

    m = load_model(variant)
    q0 = m.key_qpos[0].copy()
    # a reaching pose: both hands forward at chest height, solved by IK from the stand pose
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_kinematics(m, d)
    targets = [
        IK.IKTarget("left_hand", np.array([0.35, 0.15, 1.05])),
        IK.IKTarget("right_hand", np.array([0.30, -0.20, 0.85])),
        IK.IKTarget(
            "left_foot",
            d.site("left_foot").xpos.copy(),
            d.site("left_foot").xmat.reshape(3, 3).copy(),
        ),
        IK.IKTarget(
            "right_foot",
            d.site("right_foot").xpos.copy(),
            d.site("right_foot").xmat.reshape(3, 3).copy(),
        ),
    ]
    res = IK.solve_ik(m, targets, q0, cfg=IK.IKConfig(restarts=10))
    fig = plt.figure(figsize=(10, 5.2))
    draw(fig.add_subplot(1, 3, 1, projection="3d"), m, q0, "stand keyframe, front", 5, 0)
    draw(fig.add_subplot(1, 3, 2, projection="3d"), m, q0, "stand keyframe, side", 5, -90)
    errs = max(res.pos_errors.values())
    draw(
        fig.add_subplot(1, 3, 3, projection="3d"),
        m,
        res.q,
        f"IK reach ({res.status}, max error {errs * 1000:.2f} mm)",
        15,
        -50,
        targets=targets[:2],
        frames=False,
    )
    fig.suptitle(
        "G1 kinematic skeleton (bodies, bones, task frames; S0, kinematics only)", fontsize=10
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.motion.skeleton")
    ap.add_argument("--out", default="assets/mb5_skeleton.png")
    ap.add_argument("--variant", default="g1")
    args = ap.parse_args(argv)
    print(figure(Path(args.out), args.variant))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
