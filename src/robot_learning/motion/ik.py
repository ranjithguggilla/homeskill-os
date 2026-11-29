"""Damped least-squares inverse kinematics with joint limits and residual checks.

Each iteration stacks the weighted position (and optional orientation) errors of every target
site, takes MuJoCo's site Jacobians restricted to the active dofs and solves

    dq = J^T (J J^T + lambda^2 I)^-1 e

The damping is the singularity-robust form: small when the smallest singular value of J is
healthy and raised smoothly towards ``lambda_max`` as it approaches zero, so steps stay bounded
next to singular postures and for targets out of reach. Joint limits are enforced by clipping
and by dropping dofs that sit on a limit and would be pushed further into it, then re-solving.
A null-space term pulls the free directions towards a rest posture.

The solver never claims success it did not reach: it returns ``converged`` only when every
target meets both tolerances, ``unreachable`` when the error stops improving above tolerance
(the usual reason is a target out of reach or blocked by limits) and ``max_iters`` otherwise.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .kinematics import FREE, HINGE, SLIDE, rotation_error


@dataclass
class IKTarget:
    site: str
    pos: np.ndarray | None  # world position, or None for an orientation-only target
    rot: np.ndarray | None = None  # 3x3 world rotation, or None for position only
    pos_weight: float = 1.0
    rot_weight: float = 0.3  # metres per radian: a 0.01 rad error costs as much as 3 mm


@dataclass
class IKConfig:
    max_iters: int = 300
    tol_pos: float = 1e-4  # m
    tol_rot: float = 1e-3  # rad
    damping: str = "adaptive"  # "adaptive", "fixed" or "none" (plain pseudo-inverse)
    lambda_fixed: float = 0.05
    lambda_max: float = 0.08
    sigma_threshold: float = 0.06
    error_damping: float = 1.0  # cap lambda at this times the weighted error norm
    lambda_min: float = 1e-4
    max_step: float = 0.2  # rad per iteration per dof
    posture_gain: float = 0.05
    stall_window: int = 15
    stall_ratio: float = 1e-4  # relative improvement over the window that counts as stalled
    enforce_limits: bool = True
    restarts: int = 0  # extra attempts from random in-limit seeds when the first one fails
    seed: int = 0


@dataclass
class IKResult:
    q: np.ndarray
    status: str
    iterations: int
    pos_errors: dict[str, float]
    rot_errors: dict[str, float]
    max_step_norm: float  # largest applied step (after the per-dof cap)
    limit_violation: float
    seconds: float
    error_history: list[float] = field(default_factory=list)
    attempts: int = 1
    max_raw_step_norm: float = 0.0  # largest step the update rule asked for, before the cap

    @property
    def converged(self) -> bool:
        return self.status == "converged"


def active_dofs(model: mujoco.MjModel, joints: list[str] | None, fixed_base: bool) -> np.ndarray:
    """Velocity indices the solver may move."""
    dofs = []
    for j in range(model.njnt):
        name = model.joint(j).name
        t = int(model.jnt_type[j])
        adr = model.jnt_dofadr[j]
        if t == FREE:
            if not fixed_base and (joints is None or name in joints):
                dofs.extend(range(adr, adr + 6))
        elif joints is None or name in joints:
            dofs.append(adr)
    return np.array(dofs, dtype=int)


def _hinge_limits(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-dof lower/upper limit and the matching qpos address (-1 for unlimited dofs)."""
    lo = np.full(model.nv, -np.inf)
    hi = np.full(model.nv, np.inf)
    qadr = np.full(model.nv, -1)
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (HINGE, SLIDE):
            d = model.jnt_dofadr[j]
            qadr[d] = model.jnt_qposadr[j]
            if model.jnt_limited[j]:
                lo[d], hi[d] = model.jnt_range[j]
    return lo, hi, qadr


def _errors(data, targets, site_ids):
    errs, perr, rerr = [], {}, {}
    for t, s in zip(targets, site_ids, strict=True):
        if t.pos is not None:
            dp = t.pos - data.site_xpos[s]
            perr[t.site] = float(np.linalg.norm(dp))
            errs.append(t.pos_weight * dp)
        else:
            perr[t.site] = 0.0
        if t.rot is not None:
            dr = rotation_error(t.rot, data.site_xmat[s].reshape(3, 3))
            rerr[t.site] = float(np.linalg.norm(dr))
            errs.append(t.rot_weight * dr)
    return np.concatenate(errs), perr, rerr


def _jacobian(model, data, targets, site_ids, dofs):
    rows = []
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))
    for t, s in zip(targets, site_ids, strict=True):
        mujoco.mj_jacSite(model, data, jp, jr, s)
        if t.pos is not None:
            rows.append(t.pos_weight * jp[:, dofs])
        if t.rot is not None:
            rows.append(t.rot_weight * jr[:, dofs])
    return np.vstack(rows)


def damping(sigma_min: float, cfg: IKConfig, err_sq: float = 0.0) -> float:
    """Damping factor lambda for one iteration.

    ``adaptive``: singularity-robust, grows as the smallest singular value drops below the
    threshold. ``lm``: Levenberg-Marquardt with lambda^2 = E + w (Sugihara 2011), large far
    from the target and small near it. ``fixed``: constant. ``none``: plain pseudo-inverse.
    """
    if cfg.damping == "none":
        return 0.0
    if cfg.damping == "fixed":
        return cfg.lambda_fixed
    if cfg.damping == "lm":
        return float(np.sqrt(0.5 * err_sq + cfg.lambda_min))
    if sigma_min >= cfg.sigma_threshold:
        return cfg.lambda_min
    lam = cfg.lambda_max * np.sqrt(1 - (sigma_min / cfg.sigma_threshold) ** 2)
    # near the target the damping shrinks with the error, so reachable targets next to a
    # singular posture still converge instead of crawling (the step is small there anyway)
    lam = min(lam, cfg.error_damping * np.sqrt(err_sq))
    return max(cfg.lambda_min, lam)


def solve_ik(
    model: mujoco.MjModel,
    targets: list[IKTarget],
    q0: np.ndarray,
    *,
    joints: list[str] | None = None,
    fixed_base: bool = True,
    q_rest: np.ndarray | None = None,
    cfg: IKConfig | None = None,
    data: mujoco.MjData | None = None,
) -> IKResult:
    """Solve from ``q0``; on failure retry from up to ``cfg.restarts`` random in-limit seeds.

    A restart keeps the best configuration so far and resamples only the active hinge joints
    on the chains of the targets that still miss a tolerance (the chain is every joint between
    the target's body and the root), so chains that already converged are left alone. The
    attempt with the lowest weighted error is returned, with ``attempts`` and the total time.
    """
    from .kinematics import random_configuration

    cfg = cfg or IKConfig()
    data = data or mujoco.MjData(model)
    start = time.perf_counter()
    best = _solve_once(model, targets, q0, joints, fixed_base, q_rest, cfg, data)
    rng = np.random.default_rng(cfg.seed)
    names = joints
    if names is None:
        names = [model.joint(j).name for j in range(model.njnt) if int(model.jnt_type[j]) == HINGE]
    attempts = 1
    while not best.converged and attempts <= cfg.restarts:
        failing = [
            t.site
            for t in targets
            if best.pos_errors[t.site] > cfg.tol_pos or best.rot_errors.get(t.site, 0) > cfg.tol_rot
        ]
        chain = set()
        for site in failing:
            chain |= chain_joints(model, site)
        resample = [n for n in names if n in chain] or names
        seed = random_configuration(model, rng, margin=0.05, joints=resample, base=best.q)
        res = _solve_once(model, targets, seed, joints, fixed_base, q_rest, cfg, data)
        attempts += 1
        if (
            res.converged
            or (res.error_history[-1:] or [np.inf])[0] < (best.error_history[-1:] or [np.inf])[0]
        ):
            best = res
    best.attempts = attempts
    best.seconds = time.perf_counter() - start
    return best


def chain_joints(model: mujoco.MjModel, site: str) -> set[str]:
    """Names of the joints between a site's body and the world."""
    out = set()
    b = int(model.site_bodyid[model.site(site).id])
    while b > 0:
        for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
            out.add(model.joint(j).name)
        b = int(model.body_parentid[b])
    return out


def _solve_once(model, targets, q0, joints, fixed_base, q_rest, cfg, data) -> IKResult:
    site_ids = [model.site(t.site).id for t in targets]
    dofs = active_dofs(model, joints, fixed_base)
    lo, hi, qadr = _hinge_limits(model)
    if not cfg.enforce_limits:
        lo, hi = np.full(model.nv, -np.inf), np.full(model.nv, np.inf)
    q = q0.copy()
    q_rest = q0.copy() if q_rest is None else q_rest
    start = time.perf_counter()
    history: list[float] = []
    max_step = 0.0
    max_raw = 0.0
    status = "max_iters"
    it = 0
    for it in range(1, cfg.max_iters + 1):  # noqa: B007 - `it` is reported after the loop
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        e, perr, rerr = _errors(data, targets, site_ids)
        history.append(float(np.linalg.norm(e)))
        if all(v <= cfg.tol_pos for v in perr.values()) and all(
            v <= cfg.tol_rot for v in rerr.values()
        ):
            status = "converged"
            break
        if len(history) > cfg.stall_window:
            old = history[-cfg.stall_window - 1]
            if old - history[-1] <= cfg.stall_ratio * max(old, 1e-12):
                status = "unreachable"
                break
        jac = _jacobian(model, data, targets, site_ids, dofs)
        free = np.ones(len(dofs), dtype=bool)
        for _ in range(2):  # second pass drops dofs pinned on a limit
            jf = jac[:, free]
            u, sv, vt = np.linalg.svd(jf, full_matrices=True)
            lam = damping(float(sv[-1]) if len(sv) else 0.0, cfg, float(e @ e))
            ue = u[:, : len(sv)].T @ e
            if lam == 0.0:
                gain = np.where(sv > 1e-9, 1.0 / np.maximum(sv, 1e-12), 0.0)
            else:
                gain = sv / (sv**2 + lam**2)
            step_f = vt[: len(sv)].T @ (gain * ue)
            # exact null space of J (directions that do not move any target to first order)
            rank = int((sv > 1e-6).sum())
            null_basis = vt[rank:]
            if cfg.posture_gain > 0 and len(null_basis):
                rest = np.zeros(len(dofs))
                for k, d in enumerate(dofs):
                    if qadr[d] >= 0:
                        rest[k] = q_rest[qadr[d]] - q[qadr[d]]
                step_f = step_f + cfg.posture_gain * (null_basis.T @ (null_basis @ rest[free]))
            step = np.zeros(len(dofs))
            step[free] = step_f
            pinned = np.zeros(len(dofs), dtype=bool)
            for k, d in enumerate(dofs):
                if qadr[d] < 0 or not free[k]:
                    continue
                v = q[qadr[d]]
                if (v <= lo[d] + 1e-9 and step[k] < 0) or (v >= hi[d] - 1e-9 and step[k] > 0):
                    pinned[k] = True
            if not pinned.any():
                break
            free &= ~pinned
        raw = float(np.linalg.norm(step))
        max_raw = max(max_raw, raw) if np.isfinite(raw) else np.inf
        if not np.all(np.isfinite(step)):
            status = "numerical_failure"
            break
        scale = max(1.0, np.abs(step).max() / cfg.max_step)
        step = step / scale
        max_step = max(max_step, float(np.linalg.norm(step)))
        dv = np.zeros(model.nv)
        dv[dofs] = step
        mujoco.mj_integratePos(model, q, dv, 1.0)
        for d in dofs:
            if qadr[d] >= 0:
                q[qadr[d]] = np.clip(q[qadr[d]], lo[d], hi[d])
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    _, perr, rerr = _errors(data, targets, site_ids)
    viol = 0.0
    for d in dofs:  # only what the solver moved; inherited keyframe values are not its doing
        if qadr[d] >= 0 and np.isfinite(lo[d]):
            v = q[qadr[d]]
            viol = max(viol, lo[d] - v, v - hi[d], 0.0)
    return IKResult(
        q=q,
        status=status,
        iterations=it,
        pos_errors=perr,
        rot_errors=rerr,
        max_step_norm=max_step,
        limit_violation=float(viol),
        seconds=time.perf_counter() - start,
        error_history=history,
        max_raw_step_norm=max_raw,
    )


def targets_from_configuration(
    model: mujoco.MjModel,
    q: np.ndarray,
    sites: list[str],
    with_rotation: dict[str, bool] | None = None,
) -> list[IKTarget]:
    """Poses of ``sites`` at configuration ``q``, as IK targets (used by round-trip checks)."""
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    out = []
    for name in sites:
        s = model.site(name).id
        rot = data.site_xmat[s].reshape(3, 3).copy()
        use_rot = True if with_rotation is None else with_rotation.get(name, True)
        out.append(IKTarget(name, data.site_xpos[s].copy(), rot if use_rot else None))
    return out
