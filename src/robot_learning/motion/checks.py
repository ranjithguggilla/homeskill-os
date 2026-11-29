"""Kinematics checks for the G1: FK cross-checks, Jacobians, IK round trips, singular and
unreachable targets. Every number in the MotionBridge step-five tables comes from here.

    python -m robot_learning.motion.checks run --out reports/step5   # full run, a few minutes
    python -m robot_learning.motion.checks run --quick               # CI-sized
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from . import ik as IK
from . import kinematics as K
from .asset import DATA_DIR, TASK_FRAMES, VARIANTS, load_model

ARM = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]
LEG = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
]
WHOLE_BODY_SITES = list(TASK_FRAMES)
POS_ONLY = {"head": False}


def _q(values) -> dict:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {}
    return {
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
        "n": int(a.size),
    }


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(float(c - h), 4), round(float(c + h), 4)]


def fk_crosscheck(variant: str, n: int, seed: int) -> dict:
    """NumPy tree walk vs MuJoCo vs Pinocchio on random in-limit configurations."""
    m = load_model(variant)
    d = mujoco.MjData(m)
    tk = K.TreeKinematics(m)
    rng = np.random.default_rng(seed)
    pos_np, rot_np, pos_pin, rot_pin = [], [], [], []
    try:
        import pinocchio as pin

        pm = pin.buildModelFromMJCF(str(DATA_DIR / VARIANTS[variant][1]))
        pdata = pm.createData()
        frame_ids = {}
        for b in range(1, m.nbody):
            frame_ids[b] = pm.getFrameId(m.body(b).name, pin.FrameType.BODY)
    except ImportError:  # pragma: no cover - optional
        pin = None
    t_np = t_mj = 0.0
    for _ in range(n):
        q = K.random_configuration(m, rng)
        t0 = time.perf_counter()
        xp, xr = tk.forward(q)
        t_np += time.perf_counter() - t0
        d.qpos[:] = q
        t0 = time.perf_counter()
        mujoco.mj_kinematics(m, d)
        t_mj += time.perf_counter() - t0
        pos_np.append(np.abs(xp[1:] - d.xpos[1:]).max())
        rot_np.append(np.abs(xr[1:].reshape(-1, 9) - d.xmat[1:]).max())
        if pin is not None:
            pin.forwardKinematics(pm, pdata, K.mujoco_to_pinocchio_q(q))
            pin.updateFramePlacements(pm, pdata)
            pp = max(
                np.abs(pdata.oMf[f].translation - d.xpos[b]).max() for b, f in frame_ids.items()
            )
            pr = max(
                np.abs(pdata.oMf[f].rotation.ravel() - d.xmat[b]).max()
                for b, f in frame_ids.items()
            )
            pos_pin.append(pp)
            rot_pin.append(pr)
    out = {
        "configurations": n,
        "bodies": int(m.nbody - 1),
        "numpy_vs_mujoco_max_pos_m": float(max(pos_np)),
        "numpy_vs_mujoco_max_rot": float(max(rot_np)),
        "numpy_fk_ms": 1000 * t_np / n,
        "mujoco_fk_ms": 1000 * t_mj / n,
    }
    if pos_pin:
        out["pinocchio_vs_mujoco_max_pos_m"] = float(max(pos_pin))
        out["pinocchio_vs_mujoco_max_rot"] = float(max(rot_pin))
    return out


def link_transforms(variant: str) -> dict:
    """Stand-keyframe sanity checks with known answers (symmetry, foot height, arm length)."""
    m = load_model(variant)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_kinematics(m, d)
    lf, rf = d.site("left_foot").xpos, d.site("right_foot").xpos
    lh, rh = d.site("left_hand").xpos, d.site("right_hand").xpos
    return {
        "left_right_foot_mirror_error_m": float(np.abs(lf * [1, -1, 1] - rf).max()),
        "left_right_hand_mirror_error_m": float(np.abs(lh * [1, -1, 1] - rh).max()),
        "foot_site_height_m": float(lf[2]),
        "pelvis_height_m": float(d.body("pelvis").xpos[2]),
        "stance_width_m": float(lf[1] - rf[1]),
    }


def jacobian_checks(variant: str, n: int, seed: int) -> dict:
    """Analytic NumPy and MuJoCo Jacobians vs central finite differences, plus Pinocchio."""
    m = load_model(variant)
    d = mujoco.MjData(m)
    tk = K.TreeKinematics(m)
    rng = np.random.default_rng(seed)
    sites = [m.site(s).id for s in WHOLE_BODY_SITES]
    err_np, err_fd_p, err_fd_r, err_pin = [], [], [], []
    try:
        import pinocchio as pin

        pm = pin.buildModelFromMJCF(str(DATA_DIR / VARIANTS[variant][1]))
        pdata = pm.createData()
    except ImportError:  # pragma: no cover
        pin = None
    for _ in range(n):
        q = K.random_configuration(m, rng)
        for s in sites:
            jp, jr = K.mujoco_site_jacobian(m, d, q, s)
            ap, ar = tk.site_jacobian(q, s)
            fp, fr = K.finite_difference_jacobian(m, q, s)
            err_np.append(max(np.abs(ap - jp).max(), np.abs(ar - jr).max()))
            err_fd_p.append(np.abs(fp - jp).max())
            err_fd_r.append(np.abs(fr - jr).max())
            if pin is not None:
                pq = K.mujoco_to_pinocchio_q(q)
                pin.computeJointJacobians(pm, pdata, pq)
                pin.updateFramePlacements(pm, pdata)
                fid = pm.getFrameId(m.site(s).name)
                jw = pin.getFrameJacobian(pm, pdata, fid, pin.LOCAL_WORLD_ALIGNED)
                # Pinocchio's free-flyer linear velocity is in the base frame, MuJoCo's in the
                # world frame: rotate those three columns before comparing.
                rbase = d.xmat[1].reshape(3, 3)
                jw = jw.copy()
                jw[:, 0:3] = jw[:, 0:3] @ rbase.T
                err_pin.append(max(np.abs(jw[:3] - jp).max(), np.abs(jw[3:] - jr).max()))
    out = {
        "configurations": n,
        "sites": WHOLE_BODY_SITES,
        "numpy_vs_mujoco_max": float(max(err_np)),
        "finite_difference_vs_mujoco_max_translational": float(max(err_fd_p)),
        "finite_difference_vs_mujoco_max_rotational": float(max(err_fd_r)),
        "finite_difference_step": 1e-6,
    }
    if err_pin:
        out["pinocchio_vs_mujoco_max"] = float(max(err_pin))
    return out


def round_trips(
    variant: str,
    suite: str,
    n: int,
    restarts: int,
    seed: int,
    damping: str = "adaptive",
) -> dict:
    """Sample a configuration, take its site poses as targets, solve from the stand pose."""
    m = load_model(variant)
    q0 = m.key_qpos[0].copy()
    rng = np.random.default_rng(seed)
    if suite == "arm":
        joints, sites, fixed = ARM, ["left_hand"], True
    elif suite == "leg":
        joints, sites, fixed = LEG, ["left_foot"], True
    elif suite == "whole_body":
        joints, sites, fixed = None, WHOLE_BODY_SITES, True
    elif suite == "floating":
        joints, sites, fixed = None, WHOLE_BODY_SITES, False
    else:
        raise ValueError(suite)
    cfg = IK.IKConfig(restarts=restarts, damping=damping, seed=seed)
    data = mujoco.MjData(m)
    rows = []
    for i in range(n):
        q_true = K.random_configuration(
            m, rng, margin=0.05, joints=joints, base=q0, free_base=not fixed
        )
        if not fixed:
            q_true[2] = q0[2] + rng.uniform(-0.2, 0.2)
        targets = IK.targets_from_configuration(m, q_true, sites, POS_ONLY)
        res = IK.solve_ik(m, targets, q0, joints=joints, fixed_base=fixed, cfg=cfg, data=data)
        rows.append(
            {
                "case": i,
                "status": res.status,
                "attempts": res.attempts,
                "iterations": res.iterations,
                "seconds": res.seconds,
                "pos_err": max(res.pos_errors.values()),
                "rot_err": max(res.rot_errors.values()) if res.rot_errors else 0.0,
                "limit_violation": res.limit_violation,
                "joint_gap": float(np.abs(res.q[7:] - q_true[7:]).max()),
            }
        )
    ok = [r for r in rows if r["status"] == "converged"]
    return {
        "suite": suite,
        "variant": variant,
        "damping": damping,
        "restarts": restarts,
        "cases": n,
        "converged": len(ok),
        "rate": len(ok) / n,
        "rate_ci95": wilson(len(ok), n),
        "status_counts": {
            s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}
        },
        "pos_err_converged_m": _q([r["pos_err"] for r in ok]),
        "rot_err_converged_rad": _q([r["rot_err"] for r in ok]),
        "pos_err_all_m": _q([r["pos_err"] for r in rows]),
        "attempts": _q([r["attempts"] for r in rows]),
        "seconds": _q([r["seconds"] for r in rows]),
        "max_limit_violation_rad": max(r["limit_violation"] for r in rows),
        "same_configuration_recovered": sum(r["joint_gap"] < 1e-2 for r in ok),
        "rows": rows,
    }


def smooth_trajectory(m, rng, joints, q0, frames: int, fps: float) -> np.ndarray:
    """In-limit sinusoids around a random mid pose, one period per 2 s on average."""
    qs = np.repeat(q0[None], frames, axis=0)
    t = np.arange(frames) / fps
    for j in range(m.njnt):
        if int(m.jnt_type[j]) != K.HINGE or (joints and m.joint(j).name not in joints):
            continue
        lo, hi = m.jnt_range[j]
        span = hi - lo
        mid = rng.uniform(lo + 0.3 * span, hi - 0.3 * span)
        amp = rng.uniform(0.05, 0.25) * span
        freq = rng.uniform(0.25, 0.75)
        phase = rng.uniform(0, 2 * np.pi)
        qs[:, m.jnt_qposadr[j]] = np.clip(mid + amp * np.sin(2 * np.pi * freq * t + phase), lo, hi)
    return qs


def tracking(
    variant: str, n_traj: int, frames: int, seed: int, fixed: bool = True, restarts: int = 4
) -> dict:
    """Warm-started frame-by-frame IK on smooth motions: the regime retargeting runs in.

    Every trajectory starts from the stand pose (not from the true first frame), each later
    frame starts from the previous solution, and a frame that fails gets up to ``restarts``
    chain-local restarts.
    """
    m = load_model(variant)
    q0 = m.key_qpos[0].copy()
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(m)
    cfg = IK.IKConfig(restarts=restarts, seed=seed)
    rows = []
    for k in range(n_traj):
        traj = smooth_trajectory(m, rng, None, q0, frames, 30.0)
        if not fixed:
            t = np.arange(frames) / 30.0
            traj[:, 0] = 0.3 * t
            traj[:, 2] = q0[2] - 0.05 * (1 - np.cos(2 * np.pi * 0.5 * t))
            yaw = 0.4 * np.sin(2 * np.pi * 0.25 * t)
            traj[:, 3] = np.cos(yaw / 2)
            traj[:, 6] = np.sin(yaw / 2)
        q = q0.copy()
        q[:7] = traj[0, :7]
        for f in range(frames):
            targets = IK.targets_from_configuration(m, traj[f], WHOLE_BODY_SITES, POS_ONLY)
            res = IK.solve_ik(m, targets, q, fixed_base=fixed, cfg=cfg, data=data)
            q = res.q
            rows.append(
                {
                    "trajectory": k,
                    "frame": f,
                    "status": res.status,
                    "iterations": res.iterations,
                    "seconds": res.seconds,
                    "pos_err": max(res.pos_errors.values()),
                }
            )
    ok = [r for r in rows if r["status"] == "converged"]
    return {
        "variant": variant,
        "fixed_base": fixed,
        "restarts_per_failed_frame": restarts,
        "trajectories": n_traj,
        "frames": len(rows),
        "converged": len(ok),
        "rate": len(ok) / len(rows),
        "rate_ci95": wilson(len(ok), len(rows)),
        "iterations": _q([r["iterations"] for r in rows]),
        "ms_per_frame": _q([1000 * r["seconds"] for r in rows]),
        "pos_err_m": _q([r["pos_err"] for r in rows]),
    }


def _arm_pose(m, q0, elbow: float, wrist_pitch: float = 0.0) -> np.ndarray:
    q = q0.copy()
    for name in ARM:
        q[m.jnt_qposadr[m.joint(name).id]] = 0.0
    q[m.jnt_qposadr[m.joint("left_elbow_joint").id]] = elbow
    q[m.jnt_qposadr[m.joint("left_wrist_pitch_joint").id]] = wrist_pitch
    return q


def straight_elbow(m, q0) -> float:
    """Elbow angle that maximises shoulder-to-hand distance (the straight arm), golden search."""
    d = mujoco.MjData(m)
    anchor_j = m.joint("left_shoulder_pitch_joint").id
    lo, hi = m.jnt_range[m.joint("left_elbow_joint").id]

    def dist(e):
        d.qpos[:] = _arm_pose(m, q0, e)
        mujoco.mj_kinematics(m, d)
        return np.linalg.norm(d.site("left_hand").xpos - d.xanchor[anchor_j])

    a, b = 0.0, float(hi)
    g = (np.sqrt(5) - 1) / 2
    for _ in range(80):
        c, e = b - g * (b - a), a + g * (b - a)
        if dist(c) > dist(e):
            b = e
        else:
            a = c
    return (a + b) / 2


def singular_study(variant: str = "g1") -> dict:
    """Two real singularities of the G1 arm and how each damping rule behaves next to them.

    1. Straight elbow: the hand cannot move along the arm. Conditioning of the 3 x 7 position
       Jacobian as the elbow straightens, then position targets along the straight arm at
       fractions of its length (inside, at and beyond reach).
    2. Wrist pitch at 90 degrees: the wrist roll and yaw axes line up and the 6 x 7 pose
       Jacobian loses a rotation. Small moves along the lost direction from just short of it.
    """
    m = load_model(variant)
    d = mujoco.MjData(m)
    q0 = m.key_qpos[0].copy()
    site = m.site("left_hand").id
    dofs = IK.active_dofs(m, ARM, True)
    e_star = straight_elbow(m, q0)
    elbow_sweep = []
    for angle in np.linspace(0.4, e_star, 25):
        jp, _ = K.mujoco_site_jacobian(m, d, _arm_pose(m, q0, angle), site)
        sv = np.linalg.svd(jp[:, dofs], compute_uv=False)
        elbow_sweep.append(
            {
                "elbow_rad": float(angle),
                "sigma_min": float(sv[-1]),
                "cond": float(sv[0] / max(sv[-1], 1e-15)),
            }
        )
    q_str = _arm_pose(m, q0, e_star)
    d.qpos[:] = q_str
    mujoco.mj_kinematics(m, d)
    anchor = d.xanchor[m.joint("left_shoulder_pitch_joint").id].copy()
    hand = d.site_xpos[site].copy()
    direction = (hand - anchor) / np.linalg.norm(hand - anchor)
    reach = float(np.linalg.norm(hand - anchor))
    rng = np.random.default_rng(0)
    pts = np.zeros((20000, 3))
    for i in range(len(pts)):
        d.qpos[:] = K.random_configuration(m, rng, joints=ARM, base=q0)
        mujoco.mj_kinematics(m, d)
        pts[i] = d.site_xpos[site]
    ray = []
    for frac in (0.9, 0.97, 0.995, 1.0, 1.02, 1.1, 1.3):
        target = anchor + direction * reach * frac
        sample_best = float(np.linalg.norm(pts - target, axis=1).min())
        for mode in ("none", "fixed", "adaptive"):
            res = IK.solve_ik(
                m,
                [IK.IKTarget("left_hand", target)],
                q0,
                joints=ARM,
                cfg=IK.IKConfig(damping=mode, restarts=0),
            )
            ray.append(
                {
                    "reach_fraction": frac,
                    "damping": mode,
                    "status": res.status,
                    "residual_m": res.pos_errors["left_hand"],
                    "distance_beyond_reach_m": max(0.0, reach * (frac - 1)),
                    "sampling_best_m": sample_best,
                    "max_raw_step": res.max_raw_step_norm,
                    "iterations": res.iterations,
                    "finite": bool(np.all(np.isfinite(res.q))),
                }
            )
    # wrist singularity: the three wrist joints alone, orientation-only targets
    wrist = ["left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
    wdofs = IK.active_dofs(m, wrist, True)
    wrist_sweep = []
    for wp in np.linspace(0.0, np.pi / 2, 25):
        _, jr = K.mujoco_site_jacobian(m, d, _arm_pose(m, q0, 1.0, wp), site)
        sv = np.linalg.svd(jr[:, wdofs], compute_uv=False)
        wrist_sweep.append({"wrist_pitch_rad": float(wp), "sigma_min": float(sv[-1])})
    wrist_cases = []
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        q_start = _arm_pose(m, q0, 1.0, np.pi / 2 - eps)
        _, jr = K.mujoco_site_jacobian(m, d, q_start, site)
        u, _, _ = np.linalg.svd(jr[:, wdofs])
        lost = u[:, -1]
        d.qpos[:] = q_start
        mujoco.mj_kinematics(m, d)
        rot = K.axis_angle_mat(lost, 0.05) @ d.site_xmat[site].reshape(3, 3)
        for mode in ("none", "fixed", "adaptive"):
            res = IK.solve_ik(
                m,
                [IK.IKTarget("left_hand", None, rot, rot_weight=1.0)],
                q_start,
                joints=wrist,
                cfg=IK.IKConfig(damping=mode, restarts=0),
            )
            wrist_cases.append(
                {
                    "distance_to_singular_rad": eps,
                    "damping": mode,
                    "status": res.status,
                    "max_raw_step": res.max_raw_step_norm,
                    "rot_err_rad": res.rot_errors["left_hand"],
                    "iterations": res.iterations,
                }
            )
    return {
        "straight_elbow_rad": e_star,
        "straight_arm_length_m": reach,
        "elbow_sweep": elbow_sweep,
        "ray_cases": ray,
        "wrist_sweep": wrist_sweep,
        "wrist_cases": wrist_cases,
    }


def unreachable_classification(variant: str, n: int, seed: int) -> dict:
    """Does the solver say 'converged' only for targets it can reach?

    Reachable targets are hand positions of random arm configurations (reachable by
    construction). Unreachable targets sit on random rays from the shoulder at 3 to 20 cm past
    the farthest of 30,000 sampled hand positions. A converged answer on an "unreachable" target
    would be checked by FK and reported as a labelling error.
    """
    m = load_model(variant)
    d = mujoco.MjData(m)
    q0 = m.key_qpos[0].copy()
    site = m.site("left_hand").id
    rng = np.random.default_rng(seed)
    d.qpos[:] = q0
    mujoco.mj_kinematics(m, d)
    anchor = d.xanchor[m.joint("left_shoulder_pitch_joint").id].copy()
    pts = []
    for _ in range(30000):
        d.qpos[:] = K.random_configuration(m, rng, joints=ARM, base=q0)
        mujoco.mj_kinematics(m, d)
        pts.append(d.site_xpos[site].copy())
    pts = np.array(pts)
    r_max = float(np.linalg.norm(pts - anchor, axis=1).max())
    cfg = IK.IKConfig(restarts=4, seed=seed)
    table = {"reachable": {"converged": 0, "other": 0}, "unreachable": {"converged": 0, "other": 0}}
    excess = []
    for i in range(n):
        if i % 2 == 0:
            truth = "reachable"
            target = pts[rng.integers(len(pts))]
        else:
            truth = "unreachable"
            v = rng.normal(size=3)
            target = anchor + v / np.linalg.norm(v) * (r_max + rng.uniform(0.03, 0.20))
        res = IK.solve_ik(m, [IK.IKTarget("left_hand", target)], q0, joints=ARM, cfg=cfg)
        table[truth]["converged" if res.converged else "other"] += 1
        if truth == "unreachable":
            # the residual can never be below the distance past the reach sphere
            excess.append(res.pos_errors["left_hand"] - (np.linalg.norm(target - anchor) - r_max))
    return {
        "targets": n,
        "sampled_reach_radius_m": r_max,
        "confusion": table,
        "unreachable_residual_minus_sphere_gap_m": _q(excess),
    }


def run(out: Path, quick: bool) -> dict:
    n_fk = 20 if quick else 500
    n_jac = 3 if quick else 40
    n_rt = 10 if quick else 200
    n_wb = 5 if quick else 100
    t0 = time.perf_counter()
    report = {"quick": quick, "variants": {}}
    for variant in VARIANTS:
        report["variants"][variant] = {
            "fk": fk_crosscheck(variant, n_fk, 0),
            "link_transforms": link_transforms(variant),
            "jacobian": jacobian_checks(variant, n_jac, 1),
        }
    rt = {}
    for suite, n in (("arm", n_rt), ("leg", n_rt), ("whole_body", n_wb), ("floating", n_wb)):
        for restarts in (0, 20):
            key = f"{suite}_r{restarts}"
            rt[key] = round_trips("g1", suite, n, restarts, seed=10)
    for damping_mode in ("none", "fixed"):
        rt[f"arm_r0_{damping_mode}"] = round_trips("g1", "arm", n_rt, 0, 10, damping_mode)
    rt["hands_model_arm_r20"] = round_trips("g1_hands", "arm", n_rt, 20, seed=10)
    report["round_trips"] = rt
    nt, nf = (2, 15) if quick else (10, 60)
    report["tracking"] = {
        "fixed_base_warm_only": tracking("g1", nt, nf, 20, True, restarts=0),
        "fixed_base": tracking("g1", nt, nf, 20, True),
        "floating_base_warm_only": tracking("g1", nt, nf, 21, False, restarts=0),
        "floating_base": tracking("g1", nt, nf, 21, False),
    }
    report["singular"] = singular_study()
    report["unreachable"] = unreachable_classification("g1", 20 if quick else 300, 30)
    report["seconds"] = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    slim = json.loads(json.dumps(report))
    rows = {k: v.pop("rows") for k, v in slim["round_trips"].items()}
    (out / "kinematics.json").write_text(json.dumps(slim, indent=1))
    with open(out / "ik_round_trip_rows.jsonl", "w") as fh:
        for k, rr in rows.items():
            for r in rr:
                fh.write(json.dumps({"run": k, **r}) + "\n")
    return slim


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.motion.checks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", default="reports/step5")
    r.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    rep = run(Path(args.out), args.quick)
    for k, v in rep["round_trips"].items():
        p95 = v["pos_err_converged_m"].get("p95", float("nan"))
        print(f"{k:24s} {v['converged']}/{v['cases']}  p95 pos {p95:.2e}")
    print(f"done in {rep['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
