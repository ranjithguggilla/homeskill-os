"""HomeStride evaluation: fixed held-out scenarios, per-episode metrics, gates.

Seed ranges never used for training: held-out scenarios 3,000,000+ (30 episodes each), the sweep
development suite 4,000,000+ (10 episodes each). Training draws its own seeds from the run seed.

Success definitions (written before any run was scored):

- stand: no fall in the first 10 s (667 control steps) of a 15 s episode with command 0.
- walk_0.5 / walk_1.0: 10 s at a constant command, no fall, and RMS forward-speed error at most
  0.25 m/s. The error is measured after the first second of each command segment.
- run_1.5: 10 s at 1.5 m/s, no fall, RMS speed error at most 0.3 m/s, and an aerial phase (both
  feet off the ground for at least two consecutive control steps, 30 ms) at least once per
  second on average. Running is judged by this gait criterion, not by speed alone.
- transitions: 0 -> 0.5 -> 1.0 -> 0.5 -> 0 m/s, 3 s each, an order training never uses. Success
  is no fall and every segment's RMS error at most 0.3 m/s. Settle time per change is the time
  until the error stays under 0.2 m/s for 0.5 s.
- stop: 1.0 m/s for 5 s then 0 for 5 s; success is no fall and |v| under 0.2 m/s for the last 2 s.
- turn: 0.5 m/s with yaw rate +0.5 rad/s for 5 s then -0.5 rad/s; success is no fall and RMS
  yaw-rate error at most 0.25 rad/s.
- push_stand / push_walk: a 0.1 s horizontal push of 150-250 N in a seeded direction at 3 s;
  success is no fall within 3 s after the push (episode 6 s).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from robot_learning.envs.command import (
    CONTROL_DT,
    CommandHumanoidEnv,
    CommandSegment,
    Push,
    Scenario,
)
from robot_learning.evaluation.metrics import bootstrap_ci

S = 1.0 / CONTROL_DT  # control steps per second (66.7)


def _steps(seconds: float) -> int:
    return int(round(seconds * S))


def _push(seed: int, at_s: float) -> Push:
    rng = np.random.default_rng(seed + 17)
    angle = rng.uniform(0, 2 * np.pi)
    mag = rng.uniform(150.0, 250.0)
    return Push(_steps(at_s), (float(mag * np.cos(angle)), float(mag * np.sin(angle))))


def build_scenario(name: str, seed: int) -> Scenario:
    if name == "stand":
        return Scenario([CommandSegment(0, 0.0, 0.0)], _steps(15), stage=name)
    if name in ("walk_0.5", "walk_1.0", "run_1.5"):
        v = float(name.split("_")[1])
        return Scenario([CommandSegment(0, v, 0.0)], _steps(10), stage=name)
    if name == "transitions":
        speeds = (0.0, 0.5, 1.0, 0.5, 0.0)
        segs = [CommandSegment(_steps(3 * i), v, 0.0) for i, v in enumerate(speeds)]
        return Scenario(segs, _steps(15), stage=name)
    if name == "stop":
        segs = [CommandSegment(0, 1.0, 0.0), CommandSegment(_steps(5), 0.0, 0.0)]
        return Scenario(segs, _steps(10), stage=name)
    if name == "turn":
        segs = [CommandSegment(0, 0.5, 0.5), CommandSegment(_steps(5), 0.5, -0.5)]
        return Scenario(segs, _steps(10), stage=name)
    if name == "push_stand":
        return Scenario([CommandSegment(0, 0.0, 0.0)], _steps(6), [_push(seed, 3.0)], stage=name)
    if name == "push_walk":
        return Scenario([CommandSegment(0, 0.5, 0.0)], _steps(6), [_push(seed, 3.0)], stage=name)
    raise KeyError(f"unknown scenario {name!r}")


HELD_OUT = (
    "stand",
    "walk_0.5",
    "walk_1.0",
    "run_1.5",
    "transitions",
    "stop",
    "turn",
    "push_stand",
    "push_walk",
)
SUITES: dict[str, dict[str, Any]] = {
    "heldout": {"scenarios": HELD_OUT, "episodes": 30, "seed0": 3_000_000, "tier": "S1"},
    "dev": {"scenarios": ("stand", "walk_0.5"), "episodes": 10, "seed0": 4_000_000, "tier": "S1"},
    "hs_smoke": {"scenarios": ("stand", "walk_0.5"), "episodes": 1, "seed0": 900_100, "tier": "S0"},
}


def scenario_seeds(suite: str, scenario: str) -> list[int]:
    spec = SUITES[suite]
    offset = 1000 * list(spec["scenarios"]).index(scenario)
    return [spec["seed0"] + offset + i for i in range(spec["episodes"])]


def _settle_time(err: np.ndarray) -> float:
    """Seconds until |err| stays below 0.2 for 0.5 s; inf when it never does."""
    window = _steps(0.5)
    ok = np.abs(err) < 0.2
    for i in range(len(ok) - window + 1):
        if ok[i : i + window].all():
            return i * CONTROL_DT
    return float("inf")


def run_scenario_episode(policy, env: CommandHumanoidEnv, name: str, seed: int) -> dict[str, Any]:
    env.scenario = build_scenario(name, seed)
    obs, _ = env.reset(seed=seed)
    policy.reset(env, seed)
    sc = env.active
    vx, cmd_v, wz, cmd_w, feet, other, actions = [], [], [], [], [], [], []
    fell = nonfinite = False
    total = 0.0
    terms: dict[str, float] = {}
    while True:
        cmd = env.command
        action = policy(obs, env)
        if not np.all(np.isfinite(action)):
            nonfinite = True
            break
        obs, reward, term, trunc, info = env.step(action)
        total += reward
        cmd_v.append(cmd[0])
        cmd_w.append(cmd[1])
        vx.append(info["v_forward"])
        wz.append(info["yaw_rate"])
        feet.append(info["feet"])
        other.append(info["other_contacts"])
        actions.append(np.clip(action, -1, 1))
        if term:
            fell = True
        if term or trunc:
            terms = info.get("episode_terms", {})
            break
    n = len(vx)
    vx, cmd_v = np.array(vx), np.array(cmd_v)
    wz, cmd_w = np.array(wz), np.array(cmd_w)
    feet = np.array(feet).reshape(-1, 2)
    err = vx - cmd_v
    # error mask: skip the first second after every command change
    starts = [s.start_step for s in sc.segments]
    mask = np.zeros(n, dtype=bool)
    seg_rms = []
    for i, st in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else sc.max_steps
        lo, hi = st + _steps(1.0), min(end, n)
        if hi > lo:
            mask[lo:hi] = True
            seg_rms.append(float(np.sqrt(np.mean(err[lo:hi] ** 2))))
        else:
            seg_rms.append(float("nan"))
    rms = float(np.sqrt(np.mean(err[mask] ** 2))) if mask.any() else float("nan")
    yaw_rms = float(np.sqrt(np.mean((wz - cmd_w)[mask] ** 2))) if mask.any() else float("nan")
    airborne = (feet.sum(axis=1) == 0) if n else np.zeros(0, dtype=bool)
    aerial_events = 0
    run_len = 0
    for a in airborne:
        run_len = run_len + 1 if a else 0
        if run_len == 2:
            aerial_events += 1
    seconds = n * CONTROL_DT
    settle = []
    for i, st in enumerate(starts[1:], start=1):
        end = starts[i + 1] if i + 1 < len(starts) else sc.max_steps
        seg_err = err[st : min(end, n)]
        settle.append(_settle_time(seg_err) if len(seg_err) else float("inf"))
    acts = np.array(actions) if actions else np.zeros((1, env.model.nu))
    out = {
        "scenario": name,
        "scenario_seed": int(seed),
        "steps": n,
        "seconds": seconds,
        "fell": fell,
        "nonfinite": nonfinite,
        "episode_return": float(total),
        "rms_speed_err": rms,
        "rms_yaw_err": yaw_rms,
        "max_segment_rms": (
            float(np.nanmax(seg_rms)) if np.isfinite(seg_rms).any() else float("nan")
        ),
        "mean_speed": float(vx[mask].mean()) if mask.any() else float("nan"),
        "aerial_per_s": aerial_events / seconds if seconds else 0.0,
        "flight_fraction": float(airborne.mean()) if n else 0.0,
        "contact_steps_nonfoot": float(np.mean(np.array(other) > 0)) if n else 0.0,
        "effort": float(np.mean(acts**2)),
        "max_settle_s": float(max(settle)) if settle else 0.0,
        "end_speed": float(np.abs(vx[-_steps(2) :]).max()) if n else float("nan"),
    }
    out.update({f"term_{k}": float(v) for k, v in terms.items()})
    out["success"] = success(out, sc.max_steps)
    return out


def success(ep: dict[str, Any], max_steps: int) -> bool:
    name = ep["scenario"]
    survived = not ep["fell"] and not ep["nonfinite"] and ep["steps"] >= max_steps
    if name == "stand":
        return ep["steps"] >= _steps(10) and not ep["nonfinite"]
    if not survived:
        return False
    if name in ("walk_0.5", "walk_1.0"):
        return ep["rms_speed_err"] <= 0.25
    if name == "run_1.5":
        return ep["rms_speed_err"] <= 0.3 and ep["aerial_per_s"] >= 1.0
    if name == "transitions":
        return ep["max_segment_rms"] <= 0.3
    if name == "stop":
        return ep["end_speed"] < 0.2
    if name == "turn":
        return ep["rms_yaw_err"] <= 0.25
    return True  # push scenarios: survived the 3 s after the push


def run_suite(
    policy, suite: str, scenarios: tuple[str, ...] | None = None, env_kwargs: dict | None = None
) -> pd.DataFrame:
    env = CommandHumanoidEnv(mode="scenario", **(env_kwargs or {}))
    rows = []
    for name in scenarios or SUITES[suite]["scenarios"]:
        for seed in scenario_seeds(suite, name):
            rows.append(run_scenario_episode(policy, env, name, seed))
    env.close()
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    """Per scenario: episodes, success rate with a bootstrap interval, falls and key errors."""
    out: dict[str, Any] = {}
    for name, g in frame.groupby("scenario", sort=False):
        succ = g["success"].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(succ)
        row = {
            "episodes": int(len(g)),
            "successes": int(succ.sum()),
            "success_rate": float(succ.mean()),
            "success_ci95": [lo, hi],
            "falls": int(g["fell"].sum()),
            "mean_seconds": float(g["seconds"].mean()),
        }
        for col in (
            "rms_speed_err",
            "rms_yaw_err",
            "aerial_per_s",
            "max_settle_s",
            "effort",
            "contact_steps_nonfoot",
            "mean_speed",
        ):
            vals = g[col].replace([np.inf, -np.inf], np.nan).dropna()
            row[col] = float(vals.mean()) if len(vals) else None
        out[str(name)] = row
    return out


def _dev_values(frame: pd.DataFrame) -> np.ndarray:
    surv = np.minimum(frame["seconds"].to_numpy(dtype=float), 10.0) / 10.0
    rms = frame["rms_speed_err"].fillna(0.5).to_numpy(dtype=float)
    return surv * np.clip(1 - rms / 0.5, 0, 1)


def dev_score_se(frame: pd.DataFrame) -> float:
    vals = _dev_values(frame)
    return float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0


def dev_score(frame: pd.DataFrame) -> float:
    """Sweep score on the development suite: survived fraction of 10 s, scaled by tracking.

    Per episode: min(seconds, 10) / 10 x max(0, 1 - rms / 0.5), where rms is the forward-speed
    RMS error (taken as 0.5, i.e. no credit, when the episode ended before any error was
    measured). Averaged over every dev episode. 1.0 means ten upright seconds tracking exactly.
    """
    return float(np.mean(_dev_values(frame)))


# --------------------------------------------------------------------------------------------
# Reward-hacking checks used by the inspect tool and the reports
# --------------------------------------------------------------------------------------------


def hacking_flags(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Patterns where reward and task disagree. Each flag carries the number that tripped it.

    - ignores_command: survives walking scenarios but tracks badly (standing still and
      collecting alive/upright reward while asked to walk).
    - lunge_and_fall: in walking scenarios, falls early while moving at or above the command,
      and clearly sooner than it falls when asked to stand, i.e. buys tracking reward by
      toppling forward. A body that simply falls at the same time whatever the command is not
      flagged.
    - shuffle_air_time: positive air-time reward with more than six aerial events per second,
      which is foot flicking rather than stepping.
    - crawling: a non-foot body part touches the floor in more than 10% of steps.
    """
    flags = []
    walk = frame[frame["scenario"].isin(["walk_0.5", "walk_1.0"])]
    if len(walk):
        alive = walk[~walk["fell"]]
        if len(alive) >= 3 and alive["rms_speed_err"].mean() > 0.4:
            flags.append({"flag": "ignores_command", "value": float(alive["rms_speed_err"].mean())})
        early = walk[walk["fell"] & (walk["seconds"] < 3.0)]
        if len(early) >= max(3, len(walk) // 2):
            cmd = walk["scenario"].str.split("_").str[1].astype(float)
            fast = early["mean_speed"].fillna(0) >= 0.9 * cmd.loc[early.index]
            stand = frame[frame["scenario"] == "stand"]
            sooner = len(stand) == 0 or walk["seconds"].mean() < 0.7 * stand["seconds"].mean()
            if fast.mean() > 0.5 and sooner:
                flags.append({"flag": "lunge_and_fall", "value": float(fast.mean())})
    if (
        "term_air_time" in frame
        and frame["term_air_time"].mean() > 0
        and (frame["aerial_per_s"].mean() > 6.0)
    ):
        flags.append({"flag": "shuffle_air_time", "value": float(frame["aerial_per_s"].mean())})
    if frame["contact_steps_nonfoot"].mean() > 0.10:
        flags.append({"flag": "crawling", "value": float(frame["contact_steps_nonfoot"].mean())})
    return flags


def term_shares(frame: pd.DataFrame) -> dict[str, float]:
    """Share of the absolute episode reward each term contributes, averaged over episodes."""
    cols = [c for c in frame.columns if c.startswith("term_")]
    if not cols:
        return {}
    mags = frame[cols].abs()
    shares = mags.div(mags.sum(axis=1).replace(0, np.nan), axis=0).mean()
    return {c.removeprefix("term_"): float(v) for c, v in shares.items()}
