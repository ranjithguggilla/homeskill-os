"""Overlay replay: the scaled human targets and the two G1 retargets, frame by frame.

Draws three side-by-side 3D panels (scaled human skeleton, naive joint mapping, constrained IK),
each with the robot skeleton over the human targets, stance feet marked, and writes an animated
GIF plus a static strip of four frames for the README.
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .human import forward, keypoint_index  # noqa: E402
from .skeleton import bones  # noqa: E402

HUMAN_EDGES = [
    ("pelvis", "spine"),
    ("spine", "neck"),
    ("neck", "head"),
    *[
        e
        for s in ("left", "right")
        for e in (
            ("pelvis", f"{s}_hip"),
            (f"{s}_hip", f"{s}_knee"),
            (f"{s}_knee", f"{s}_ankle"),
            (f"{s}_ankle", f"{s}_toe"),
            ("spine", f"{s}_shoulder"),
            (f"{s}_shoulder", f"{s}_elbow"),
            (f"{s}_elbow", f"{s}_wrist"),
        )
    ],
]


def _scaled_human(ep, tg):
    """Human skeleton drawn with the per-chain scaling used for the targets."""
    gpos, _ = forward(ep)
    idx = keypoint_index(ep)
    kp = {k: gpos[:, i] for k, i in idx.items()}
    out = dict(tg.pos)
    pelvis = kp["pelvis"]
    for k in ("spine", "neck"):
        out[k] = tg.pos["pelvis"] + tg.scales["trunk"] * (kp[k] - pelvis)
    for s in ("left", "right"):
        out[f"{s}_toe"] = tg.pos[f"{s}_ankle"] + tg.scales["leg"] * (
            kp[f"{s}_toe"] - kp[f"{s}_ankle"]
        )
    return out


def _draw(ax, robot, q, human, f, tg, title):
    ax.cla()
    for a, b in HUMAN_EDGES:
        p = np.stack([human[a][f], human[b][f]])
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color="#9aa5b1", lw=3, alpha=0.8)
    if q is not None:
        robot.fk(q[f])
        for a, b in bones(robot.model, robot.data):
            p = np.stack([a, b])
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color="#1f5fa8", lw=1.8)
        for s in ("left", "right"):
            c = "#d1495b" if tg.stance[s][f] else "#2e8540"
            p = robot.point(f"{s}_ankle")
            ax.scatter([p[0]], [p[1]], [p[2]], color=c, s=18)
            w = robot.point(f"{s}_wrist")
            t = tg.pos[f"{s}_wrist"][f]
            ax.plot([w[0], t[0]], [w[1], t[1]], [w[2], t[2]], color="#e07a1f", lw=1)
    c = tg.pos["pelvis"][f]
    ax.set_xlim(c[0] - 0.6, c[0] + 0.6)
    ax.set_ylim(c[1] - 0.6, c[1] + 0.6)
    ax.set_zlim(0, 1.3)
    ax.set_box_aspect((1, 1, 1.08))
    ax.view_init(elev=12, azim=-60)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_title(title, fontsize=9)


def render(
    ep, robot, tg, qs: dict, out_gif: Path, out_png: Path, stride: int = 2, max_frames: int = 90
) -> None:
    human = _scaled_human(ep, tg)
    n = len(tg.time)
    panels = [
        ("scaled human targets", None),
        ("naive joint mapping", qs["naive"]),
        ("constrained IK", qs["ik"]),
    ]
    frames = []
    fig = plt.figure(figsize=(9, 3.4), dpi=90)
    axes = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    picks = list(range(0, n, stride))[:max_frames]
    for f in picks:
        for ax, (title, q) in zip(axes, panels, strict=True):
            _draw(ax, robot, q, human, f, tg, title)
        fig.suptitle(
            f"{ep.episode_id}  t = {tg.time[f]:.2f} s   (grey: human, blue: G1, red foot: stance)",
            fontsize=9,
        )
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_gif, frames, duration=stride / 30.0, loop=0)
    # static strip: four moments, naive and IK rows
    moments = np.linspace(0, n - 1, 4).astype(int)
    fig = plt.figure(figsize=(11, 5.6), dpi=110)
    for r, (title, q) in enumerate(panels[1:]):
        for c, f in enumerate(moments):
            ax = fig.add_subplot(2, 4, r * 4 + c + 1, projection="3d")
            _draw(ax, robot, q, human, f, tg, f"{title}, t = {tg.time[f]:.1f} s")
    fig.suptitle(
        f"{ep.episode_id}: grey = scaled human targets, blue = G1, orange = wrist error",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
