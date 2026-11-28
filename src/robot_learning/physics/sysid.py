"""Synthetic system identification on the HomeStride body.

A "target" simulator carries hidden dynamics (drawn from the training ranges with a fixed seed);
we only see its sensor traces, the way a lab only sees encoder logs from a real robot. The
identifier fits the dynamics parameters of a model simulator to those traces and is judged on
traces from commands it never fitted on.

Two experiments, because no single test excites every parameter:

gantry  the torso is bolted in the air 0.6 m above the start pose (free joint removed) and
        every joint is driven with a chirp. Joint angles depend on link mass (gravity load and
        inertia), joint damping, actuator strength and actuator lag. Floor friction and a torso
        payload cannot show up here: the feet never touch anything and the torso cannot move.
drag    the torso is bolted 0.14 m lower than its start height (feet 3 cm into the floor), so
        the feet press on the floor while hip abduction and rotation are swept with a chirp.
        The feet drag and slip, which is the only place floor friction leaves a trace; the
        torso cannot move, so payload stays invisible.
floor   the free-standing robot gets an open-loop action sequence and a sideways push, and we
        log the torso position and the foot positions for 0.6 s. Foot sliding depends on
        friction, the torso's response to the push depends on its mass.

Fitting: a coarse grid search over the parameters gives the three best start points, then
bounded nonlinear least squares (lmfit, trust region reflective) refines each and the lowest
cost wins. Gantry parameters are fitted first and held fixed in the drag fit (friction), and
both are held fixed in the floor fit (payload). Identifiability is read from the Jacobian of
the residuals at the solution (normalised sensitivities, condition number, parameter
correlation).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from robot_learning.envs.command import ACTION_SCALE, CONTROL_DT, _model_xml
from robot_learning.physics import randomization as rz

GANTRY_PARAMS = ("mass_scale", "damping_scale", "strength_scale", "motor_tau_s")
DRAG_PARAMS = ("friction_scale",)
FLOOR_PARAMS = ("payload_kg",)
ALL_PARAMS = GANTRY_PARAMS + DRAG_PARAMS + FLOOR_PARAMS
MEAS_NOISE_RAD = 0.002  # encoder noise added to the target's joint traces
MEAS_NOISE_M = 0.002  # position noise on the floor experiment's torso and foot traces


def gantry_xml(torso_z: float = 2.0) -> Path:
    """Humanoid model with the free joint removed and the torso bolted at ``torso_z`` [m]."""
    src = _model_xml()
    text = src.read_text()
    root = next(line for line in text.splitlines() if 'name="root"' in line and "free" in line)
    text = text.replace(root + "\n", "")
    text = text.replace(
        '<body name="torso" pos="0 0 1.4">', f'<body name="torso" pos="0 0 {torso_z}">'
    )
    out = src.with_name(f"humanoid_gantry_{torso_z:.2f}.xml")
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return out


@dataclass
class Rig:
    """A model plus the indices the dynamics writer needs."""

    model: mujoco.MjModel
    data: mujoco.MjData
    nominal: rz.NominalModel
    torso: int
    floor: int
    dofs: np.ndarray
    qidx: np.ndarray
    free: bool
    frame_skip: int = 5
    kind: str = "gantry"

    @classmethod
    def build(cls, kind: str, timestep: float | None = None) -> Rig:
        if kind not in ("gantry", "drag", "floor"):
            raise ValueError(f"unknown rig {kind!r}")
        path = {"gantry": gantry_xml(2.0), "drag": gantry_xml(1.26)}.get(kind) or _model_xml()
        model = mujoco.MjModel.from_xml_path(str(path))
        frame_skip = 5
        if timestep is not None:
            frame_skip = int(round(CONTROL_DT / timestep))
            model.opt.timestep = CONTROL_DT / frame_skip
        data = mujoco.MjData(model)
        jids = model.actuator_trnid[:, 0]
        return cls(
            model,
            data,
            rz.NominalModel.capture(model),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
            model.jnt_dofadr[jids].astype(int),
            model.jnt_qposadr[jids].astype(int),
            kind == "floor",
            frame_skip,
            kind,
        )


# action indices of hip_x and hip_z on both sides. Hip flexion (hip_y) is left out on purpose:
# it lifts the foot, and with it in the sweep the feet touched the floor only ~30% of the time.
HIPS = (3, 4, 7, 8)


def drag_actions(a: np.ndarray) -> np.ndarray:
    """Drag rig: only hip abduction and rotation move, so the feet slide across the floor."""
    out = np.zeros_like(a)
    out[:, HIPS] = a[:, HIPS]
    return out


def excitation(kind: str, seed: int, steps: int, n: int = 17) -> np.ndarray:
    """Normalised action sequences in [-1, 1].

    chirp      per-joint sweep 0.5 -> 4 Hz with random phase and amplitude 0.4-0.8 (fitting)
    multisine  three random frequencies in 0.3-5 Hz per joint (held-out commands)
    steps      piecewise-constant random levels held 0.15-0.45 s (held-out commands)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(steps) * CONTROL_DT
    if kind == "chirp":
        f0, f1 = 0.5, 4.0
        T = t[-1] if steps > 1 else 1.0
        phase = 2 * np.pi * (f0 * t + (f1 - f0) * t**2 / (2 * T))
        amp = rng.uniform(0.4, 0.8, n)
        off = rng.uniform(0, 2 * np.pi, n)
        return np.clip(amp * np.sin(phase[:, None] + off), -1, 1)
    if kind == "multisine":
        out = np.zeros((steps, n))
        for _ in range(3):
            f = rng.uniform(0.3, 5.0, n)
            out += rng.uniform(0.15, 0.3, n) * np.sin(
                2 * np.pi * f * t[:, None] + rng.uniform(0, 6, n)
            )
        return np.clip(out, -1, 1)
    if kind == "steps":
        out = np.zeros((steps, n))
        i = 0
        while i < steps:
            hold = int(rng.integers(10, 30))
            out[i : i + hold] = rng.uniform(-0.7, 0.7, n)
            i += hold
        return out
    raise ValueError(f"unknown excitation {kind!r}")


def simulate(
    rig: Rig,
    values: dict[str, float],
    actions: np.ndarray,
    push: tuple[float, float] | None = None,
) -> np.ndarray:
    """Roll the rig forward under ``values`` and return the logged trace.

    Gantry: joint angles (T x 17). Drag: joint angles and both foot xy (T x 21). Floor: torso
    xyz and both foot xy (T x 7). The push, if any,
    acts on the torso from 0.3 s to 0.4 s.
    """
    m, d = rig.model, rig.data
    dyn = rz.Dynamics({**rz.NOMINAL, **values}, source="fixed")
    rz.apply(
        m,
        d,
        rig.nominal,
        dyn,
        torso=rig.torso,
        floor=rig.floor,
        dofs=rig.dofs,
        rng=np.random.default_rng(0),
    )
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    lag = rz.ActuatorLag(dyn["motor_tau_s"], CONTROL_DT, m.nu)
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f) for f in ("right_foot", "left_foot")]
    rows = []
    push_steps = (int(0.3 / CONTROL_DT), int(0.4 / CONTROL_DT))
    for t, a in enumerate(actions):
        d.ctrl[:] = lag(a) * ACTION_SCALE
        d.xfrc_applied[rig.torso, :] = 0.0
        if push is not None and push_steps[0] <= t < push_steps[1]:
            d.xfrc_applied[rig.torso, 0:2] = push
        mujoco.mj_step(m, d, nstep=rig.frame_skip)
        if rig.free:
            rows.append(
                np.concatenate([d.xpos[rig.torso], d.xpos[feet[0], :2], d.xpos[feet[1], :2]])
            )
        elif rig.kind == "drag":
            rows.append(
                np.concatenate([d.qpos[rig.qidx], d.xpos[feet[0], :2], d.xpos[feet[1], :2]])
            )
        else:
            rows.append(d.qpos[rig.qidx].copy())
    return np.array(rows)


# --------------------------------------------------------------------------------------------
# Experiments and fitting
# --------------------------------------------------------------------------------------------

BOUNDS: dict[str, tuple[float, float]] = {
    # search box: wider than the training ranges so the truth is never on the edge
    "mass_scale": (0.7, 1.3),
    "damping_scale": (0.4, 1.8),
    "strength_scale": (0.7, 1.3),
    "motor_tau_s": (0.0, 0.05),
    "friction_scale": (0.2, 2.0),
    "payload_kg": (0.0, 6.0),
}
GRID = {
    "mass_scale": (0.8, 1.0, 1.2),
    "damping_scale": (0.6, 1.0, 1.4),
    "strength_scale": (0.8, 1.0, 1.2),
    "motor_tau_s": (0.0, 0.015, 0.03),
    "friction_scale": (0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6),
    "payload_kg": (0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
}
FLOOR_PUSH = (0.0, 120.0)  # N, world y


@dataclass
class Experiment:
    kind: str  # gantry, drag or floor
    actions: list[np.ndarray]
    observed: list[np.ndarray]

    def residuals(self, rig: Rig, values: dict[str, float]) -> np.ndarray:
        push = FLOOR_PUSH if self.kind == "floor" else None
        scale = 1.0 / (MEAS_NOISE_M if self.kind == "floor" else MEAS_NOISE_RAD)
        res = [
            (simulate(rig, values, a, push) - y).ravel() * scale
            for a, y in zip(self.actions, self.observed, strict=True)
        ]
        return np.concatenate(res)


def record(
    rig: Rig,
    hidden: dict[str, float],
    kind: str,
    seeds: list[int],
    excite: str,
    steps: int,
    noise_seed: int,
) -> Experiment:
    """Traces from the target simulator, with measurement noise."""
    rng = np.random.default_rng(noise_seed)
    sigma = MEAS_NOISE_M if kind == "floor" else MEAS_NOISE_RAD
    acts, obs = [], []
    push = FLOOR_PUSH if kind == "floor" else None
    for s in seeds:
        a = excitation(excite, s, steps)
        if kind == "floor":
            a = 0.35 * a  # gentle enough that the robot is still upright when pushed
        elif kind == "drag":
            a = drag_actions(a)
        y = simulate(rig, hidden, a, push)
        acts.append(a)
        obs.append(y + rng.normal(0, sigma, y.shape))
    return Experiment(kind, acts, obs)


def rms(exp: Experiment, rig: Rig, values: dict[str, float]) -> float:
    """RMS trace error in physical units (rad for gantry, m for floor)."""
    push = FLOOR_PUSH if exp.kind == "floor" else None
    errs = [
        simulate(rig, values, a, push) - y for a, y in zip(exp.actions, exp.observed, strict=True)
    ]
    return float(np.sqrt(np.mean(np.concatenate([e.ravel() for e in errs]) ** 2)))


def grid_search(
    exp: Experiment, rig: Rig, names: tuple[str, ...], fixed: dict[str, float], keep: int = 3
) -> tuple[list[dict[str, float]], int]:
    """Every grid point's cost; returns the ``keep`` best points (best first) and the count."""
    scored, evals = [], 0
    for combo in itertools.product(*(GRID[n] for n in names)):
        vals = {**fixed, **dict(zip(names, combo, strict=True))}
        scored.append((float(np.sum(exp.residuals(rig, vals) ** 2)), vals))
        evals += 1
    scored.sort(key=lambda x: x[0])
    return [v for _, v in scored[:keep]], evals


def multistart_fit(
    exp: Experiment,
    rig: Rig,
    names: tuple[str, ...],
    starts: list[dict[str, float]],
    fixed: dict[str, float],
) -> dict[str, Any]:
    """Least squares from each start; the lowest chi-square wins."""
    fits = [least_squares_fit(exp, rig, names, s, fixed) for s in starts]
    best = min(fits, key=lambda f: f["chisqr"])
    best["nfev"] = sum(f["nfev"] for f in fits)
    best["starts"] = len(fits)
    return best


def least_squares_fit(
    exp: Experiment,
    rig: Rig,
    names: tuple[str, ...],
    start: dict[str, float],
    fixed: dict[str, float],
) -> dict[str, Any]:
    import lmfit

    params = lmfit.Parameters()
    for n in names:
        lo, hi = BOUNDS[n]
        params.add(n, value=float(np.clip(start[n], lo, hi)), min=lo, max=hi)

    def fn(p):
        return exp.residuals(rig, {**fixed, **{n: p[n].value for n in names}})

    out = lmfit.minimize(fn, params, method="least_squares", diff_step=1e-3, max_nfev=200)
    est = {**fixed, **{n: float(out.params[n].value) for n in names}}
    stderr = {n: (float(out.params[n].stderr) if out.params[n].stderr else None) for n in names}
    return {"values": est, "stderr": stderr, "nfev": int(out.nfev), "chisqr": float(out.chisqr)}


def sensitivity(
    exp: Experiment, rig: Rig, at: dict[str, float], names: tuple[str, ...] = ALL_PARAMS
) -> dict[str, Any]:
    """Finite-difference Jacobian of the residuals, each column scaled by its search range.

    ``norm`` is the column norm (how strongly the traces react to a full-range change of that
    parameter); a zero norm means the experiment cannot see the parameter at all. The condition
    number and correlations are computed over the columns with non-zero norm.
    """
    base = exp.residuals(rig, at)
    cols = []
    for n in names:
        lo, hi = BOUNDS[n]
        h = 0.02 * (hi - lo)
        up = dict(at)
        up[n] = min(at[n] + h, hi) if at[n] + h <= hi else at[n] - h
        step = up[n] - at[n]
        cols.append((exp.residuals(rig, up) - base) / step * (hi - lo))
    J = np.stack(cols, axis=1)
    norms = np.linalg.norm(J, axis=0)
    seen = norms > 1e-6 * max(norms.max(), 1e-12)
    Js = J[:, seen]
    sv = np.linalg.svd(Js, compute_uv=False) if Js.size else np.array([])
    cond = float(sv[0] / sv[-1]) if len(sv) and sv[-1] > 0 else float("inf")
    corr = None
    if Js.shape[1] > 1:
        cov = np.linalg.pinv(Js.T @ Js)
        sd = np.sqrt(np.diag(cov))
        corr = (cov / np.outer(sd, sd)).tolist()
    return {
        "params": list(names),
        "norm": {n: float(v) for n, v in zip(names, norms, strict=True)},
        "visible": {n: bool(v) for n, v in zip(names, seen, strict=True)},
        "condition_number": cond,
        "visible_params": [n for n, v in zip(names, seen, strict=True) if v],
        "correlation": corr,
    }


def hidden_dynamics(seed: int) -> dict[str, float]:
    """Hidden target parameters: the identified six drawn from the training ranges."""
    rng = np.random.default_rng(seed)
    return {n: float(rng.uniform(*rz.TRAIN_RANGES[n])) for n in ALL_PARAMS}


def identify(hidden: dict[str, float], case_seed: int, quick: bool = False) -> dict[str, Any]:
    """Run both experiments against one hidden parameter set and report the fit."""
    g_rig, d_rig, f_rig = Rig.build("gantry"), Rig.build("drag"), Rig.build("floor")
    rigs = {"gantry": g_rig, "drag": d_rig, "floor": f_rig}
    # 1 s gantry and drag windows, 0.6 s floor windows. A first version fitted two 2 s chirps;
    # the longer horizon made the cost surface rugged enough that least squares stopped in local
    # minima (held-out error 9-24x the noise floor, reports/step3/sysid_2s_traces.json). Several
    # short windows and three starts per stage fixed that.
    steps_g, steps_f = 67, 40
    n_tr = 1 if quick else 3
    keep = 1 if quick else 3
    base = 10_000 * case_seed
    g_train = record(
        g_rig, hidden, "gantry", [base + i for i in range(n_tr)], "chirp", steps_g, base
    )
    d_train = record(
        d_rig, hidden, "drag", [base + 100 + i for i in range(n_tr)], "chirp", steps_g, base + 5
    )
    f_train = record(
        f_rig, hidden, "floor", [base + i for i in range(n_tr)], "chirp", steps_f, base + 1
    )
    held = {
        "gantry_multisine": record(
            g_rig, hidden, "gantry", [base + 500], "multisine", steps_g, base + 2
        ),
        "gantry_steps": record(g_rig, hidden, "gantry", [base + 501], "steps", steps_g, base + 3),
        "drag_multisine": record(
            d_rig, hidden, "drag", [base + 503], "multisine", steps_g, base + 6
        ),
        "floor_multisine": record(
            f_rig, hidden, "floor", [base + 502], "multisine", steps_f, base + 4
        ),
    }
    nominal = {n: rz.NOMINAL[n] for n in ALL_PARAMS}
    # gantry first, floor second with the gantry estimates fixed
    g_starts, g_evals = grid_search(g_train, g_rig, GANTRY_PARAMS, {**nominal}, keep)
    g_fit = multistart_fit(g_train, g_rig, GANTRY_PARAMS, g_starts, {**nominal})
    fixed = {**nominal, **{n: g_fit["values"][n] for n in GANTRY_PARAMS}}
    d_starts, d_evals = grid_search(d_train, d_rig, DRAG_PARAMS, fixed, keep)
    d_fit = multistart_fit(d_train, d_rig, DRAG_PARAMS, d_starts, fixed)
    fixed = {**fixed, **{n: d_fit["values"][n] for n in DRAG_PARAMS}}
    f_starts, f_evals = grid_search(f_train, f_rig, FLOOR_PARAMS, fixed, keep)
    f_fit = multistart_fit(f_train, f_rig, FLOOR_PARAMS, f_starts, fixed)
    g_start, d_start, f_start = g_starts[0], d_starts[0], f_starts[0]
    est = f_fit["values"]
    # grid-only answer: each stage's grid point, chained the same way
    grid_only = {**nominal, **{n: g_start[n] for n in GANTRY_PARAMS}}
    grid_only.update({n: d_start[n] for n in DRAG_PARAMS})
    grid_only.update({n: f_start[n] for n in FLOOR_PARAMS})

    def trace_errors(values):
        out = {}
        for name, exp in held.items():
            out[name] = rms(exp, rigs[name.split("_")[0]], values)
        return out

    errs = {
        "nominal": trace_errors(nominal),
        "grid": trace_errors(grid_only),
        "fitted": trace_errors(est),
        "true": trace_errors(hidden),
    }
    return {
        "case_seed": case_seed,
        "hidden": hidden,
        "estimate": {n: est[n] for n in ALL_PARAMS},
        "grid_estimate": {n: grid_only[n] for n in ALL_PARAMS},
        "abs_error": {n: abs(est[n] - hidden[n]) for n in ALL_PARAMS},
        "grid_abs_error": {n: abs(grid_only[n] - hidden[n]) for n in ALL_PARAMS},
        "stderr": {**g_fit["stderr"], **d_fit["stderr"], **f_fit["stderr"]},
        "heldout_rms": errs,
        "evals": {
            "grid": g_evals + d_evals + f_evals,
            "least_squares": g_fit["nfev"] + d_fit["nfev"] + f_fit["nfev"],
        },
        "sensitivity": {
            "gantry": sensitivity(g_train, g_rig, est),
            "drag": sensitivity(d_train, d_rig, est),
            "floor": sensitivity(f_train, f_rig, est),
        },
    }


def timestep_check(seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, Any]:
    """Integration error of the 3 ms physics step against 1.5 ms and 0.75 ms references.

    Same control period (15 ms), same actions. Reports RMS joint-angle difference on the gantry
    chirp and RMS torso-position difference on the floor push trace, each against the finest step.
    """
    out: dict[str, Any] = {"control_dt": CONTROL_DT, "cases": []}
    for kind, steps in (("gantry", 133), ("floor", 80)):
        for s in seeds:
            a = excitation("chirp", 90_000 + s, steps)
            if kind == "floor":
                a = 0.35 * a
            traces = {}
            for dt in (0.003, 0.0015, 0.00075):
                rig = Rig.build(kind, timestep=dt)
                assert abs(rig.model.opt.timestep * rig.frame_skip - CONTROL_DT) < 1e-12
                traces[dt] = simulate(rig, {}, a, FLOOR_PUSH if kind == "floor" else None)
            ref = traces[0.00075]
            sl = slice(0, 3) if kind == "floor" else slice(None)
            out["cases"].append(
                {
                    "kind": kind,
                    "seed": s,
                    "rms_3ms_vs_0p75ms": float(
                        np.sqrt(np.mean((traces[0.003][:, sl] - ref[:, sl]) ** 2))
                    ),
                    "rms_1p5ms_vs_0p75ms": float(
                        np.sqrt(np.mean((traces[0.0015][:, sl] - ref[:, sl]) ** 2))
                    ),
                    "unit": "m" if kind == "floor" else "rad",
                }
            )
    return out
