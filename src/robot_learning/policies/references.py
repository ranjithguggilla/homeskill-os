"""Human reference motions for the tracking reward, from the step-six retargeted CMU clips.

Only train and dev performers are used (02, 07, 16, 70 and 15, 64); performer 69 and the other
test performers stay test-only. The clips are retargeted onto the mesh-free G1 (no hands), so
only the 14 arm joints are taken; they carry the same names in the hands model.

A human clip is not phase-aligned with a HomeCarry plan, so it is time-warped onto it: the
frame where the wrists are lowest relative to the pelvis is the "reach" pose. The clip from its
first frame to that pose fills the reach phase; the reach pose is held through the grasp; the
clip played on from the reach pose (the rise) fills the lift; the last rise pose is held while
walking; the rise played backwards fills the place phase; the reach pose is held through the
release; and the reach played backwards fills the retreat. This is a pose prior, not a
demonstration of the task: the person reached for something else, at another height.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..envs.carry import CONTROL_DT
from ..motion.asset import load_model

ARM_NAMES = [
    f"{s}_{j}_joint"
    for s in ("left", "right")
    for j in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
]
# reaching, picking and lifting clips from train/dev performers only
HUMAN_CLIPS = ("02_06", "15_06", "15_07", "64_26", "64_27", "64_28", "64_29", "64_30")
TEST_PERFORMERS = ("08", "26", "69")


def load_human_refs(store: Path = Path("runs/step6/retarget")) -> list[dict]:
    """Arm trajectories plus the reach frame of each clip; refuses test performers."""
    m = load_model("g1")
    d = mujoco.MjData(m)
    qadr = [m.jnt_qposadr[m.joint(n).id] for n in ARM_NAMES]
    wl, wr = m.body("left_wrist_yaw_link").id, m.body("right_wrist_yaw_link").id
    out = []
    for c in HUMAN_CLIPS:
        if c.split("_")[0] in TEST_PERFORMERS:
            raise ValueError(f"{c} is a test performer")
        path = store / f"cmu-{c}.ik.npy"
        if not path.exists():
            continue
        q = np.load(path)
        rel = []
        for row in q:
            d.qpos[:] = row
            mujoco.mj_kinematics(m, d)
            rel.append(0.5 * (d.xpos[wl][2] + d.xpos[wr][2]) - d.xpos[1][2])
        out.append({"clip": c, "arms": q[:, qadr].copy(), "reach_frame": int(np.argmin(rel))})
    return out


def _resample(a: np.ndarray, n: int) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, a.shape[1]))
    if len(a) == 1:
        return np.repeat(a, n, axis=0)
    x = np.linspace(0, len(a) - 1, n)
    i0 = np.floor(x).astype(int)
    i1 = np.minimum(i0 + 1, len(a) - 1)
    w = (x - i0)[:, None]
    return a[i0] * (1 - w) + a[i1] * w


def warp_human_reference(clip: dict, plan, q_ready: np.ndarray, n_steps: int) -> np.ndarray:
    """(n_steps, 14) arm reference over the plan's absolute control steps."""
    arms, rf = clip["arms"], max(clip["reach_frame"], 1)
    reach = arms[: rf + 1]
    rise = arms[rf:] if len(arms) - rf > 1 else arms[rf:][[0, 0]]
    out = np.repeat(q_ready[None], n_steps, axis=0)

    def span(name):
        t0, t1 = plan.phase_span(name)
        return int(round(t0 / CONTROL_DT)), int(round(t1 / CONTROL_DT))

    pieces = {
        "reach": reach,
        "grasp": reach[-1:],
        "lift": rise,
        "transport": rise[-1:],
        "place": rise[::-1],
        "release": reach[-1:],
        "retreat": reach[::-1],
        "stop": reach[:1],
    }
    for name, seg in pieces.items():
        a, b = span(name)
        b = min(b, n_steps)
        if b > a:
            out[a:b] = _resample(seg, b - a)
    t_end = int(round(plan.phases[-1].t1 / CONTROL_DT))
    if t_end < n_steps:
        out[t_end:] = reach[0]
    return out
