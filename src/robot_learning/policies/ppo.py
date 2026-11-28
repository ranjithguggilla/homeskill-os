"""PPO adapter around Stable-Baselines3 with checkpoints and DuckDB telemetry."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure as configure_logger
from stable_baselines3.common.utils import ConstantSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from robot_learning.common import telemetry
from robot_learning.common.config import TrainConfig
from robot_learning.common.provenance import hardware_summary, library_versions, source_hash

TRAIN_KEYS = {
    "train/approx_kl": "approx_kl",
    "train/clip_fraction": "clip_fraction",
    "train/entropy_loss": "entropy_loss",
    "train/value_loss": "value_loss",
    "train/policy_gradient_loss": "policy_gradient_loss",
    "train/explained_variance": "explained_variance",
    "train/std": "std",
}


class TelemetryCallback(BaseCallback):
    """Writes one telemetry row per PPO update, saves checkpoints and enforces the time budget."""

    def __init__(
        self, con, run_id: str, run_dir: Path, checkpoint_every: int, wall_clock_budget_s: float
    ):
        super().__init__()
        self.con, self.run_id, self.run_dir = con, run_id, run_dir
        self.checkpoint_every = checkpoint_every
        self.budget = wall_clock_budget_s
        self.t0 = time.perf_counter()
        self.next_ckpt = checkpoint_every
        self.budget_hit = False
        self.term_sums: dict[str, float] = {}
        self.episodes = 0
        self.stage = ""
        self.episode_rows: list[dict[str, Any]] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            terms = info.get("episode_terms")
            if terms:
                self.episodes += 1
                for k, v in terms.items():
                    self.term_sums[k] = self.term_sums.get(k, 0.0) + float(v)
            if info.get("curriculum_stage"):
                self.stage = info["curriculum_stage"]
            summary = info.get("episode_summary")
            if summary is not None:
                dyn = (info.get("episode_dynamics") or {}).get("values", {})
                self.episode_rows.append(
                    {
                        "timesteps": int(self.num_timesteps),
                        "stage": summary.get("stage", ""),
                        "length": int(summary["length"]),
                        "fell": bool(summary.get("terminated", False)),
                        "rms_speed_err": float(summary["rms_speed_err"]),
                        **{k: float(v) for k, v in dyn.items()},
                    }
                )
        if self.num_timesteps >= self.next_ckpt:
            save_checkpoint(self.model, self.run_dir / "checkpoints" / f"step_{self.num_timesteps}")
            self.next_ckpt += self.checkpoint_every
        if time.perf_counter() - self.t0 > self.budget:
            self.budget_hit = True
            return False
        return True

    def log_iteration(self) -> None:
        """Write one telemetry row after a PPO iteration (rollout plus update) has finished.

        Called by ``train`` after each one-iteration ``learn`` call. SB3 dumps its logger before
        the update, so the train/* values read here belong to the update that just ran.
        """
        values = self.model.logger.name_to_value
        ep_info = list(self.model.ep_info_buffer or [])
        elapsed = time.perf_counter() - self.t0
        row: dict[str, Any] = {
            "timesteps": int(self.model.num_timesteps),
            "wall_time_s": elapsed,
            "fps": self.model.num_timesteps / max(elapsed, 1e-9),
            "ep_rew_mean": float(np.mean([e["r"] for e in ep_info])) if ep_info else None,
            "ep_len_mean": float(np.mean([e["l"] for e in ep_info])) if ep_info else None,
        }
        for key, col in TRAIN_KEYS.items():
            row[col] = float(values[key]) if key in values else None
        row["learning_rate"] = current_lr(self.model)
        telemetry.log_train_row(self.con, self.run_id, row)
        telemetry.log_train_episodes(self.con, self.run_id, self.episode_rows)
        self.episode_rows = []
        if self.episodes:
            telemetry.log_term_rows(
                self.con,
                self.run_id,
                int(self.model.num_timesteps),
                self.stage,
                self.episodes,
                {k: v / self.episodes for k, v in self.term_sums.items()},
            )
        self.term_sums, self.episodes = {}, 0


def current_lr(model: PPO) -> float:
    return float(model.lr_schedule(1.0))


def adapt_learning_rate(lr: float, approx_kl: float | None, p) -> float:
    """The KL-adaptive rule from ``PPOParams``: shrink on big updates, grow on tiny ones.

    Written before the step-three runs: target 0.02, factor 1.5, bounds [1e-5, 1e-3]. A missing
    or non-finite KL leaves the rate unchanged.
    """
    if p.kl_adaptive_target is None or approx_kl is None or not np.isfinite(approx_kl):
        return lr
    if approx_kl > 2.0 * p.kl_adaptive_target:
        lr = lr / 1.5
    elif approx_kl < 0.5 * p.kl_adaptive_target:
        lr = lr * 1.5
    return float(min(max(lr, p.lr_min), p.lr_max))


def set_learning_rate(model: PPO, lr: float) -> None:
    model.lr_schedule = ConstantSchedule(lr)
    model.learning_rate = lr


def save_checkpoint(model: PPO, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save(path / "model.zip")
    env = model.get_env()
    if isinstance(env, VecNormalize):
        env.save(str(path / "vecnormalize.pkl"))
    if env is not None:
        try:
            states = env.env_method("get_curriculum_state")
        except AttributeError:
            states = []
        if states and states[0] is not None:
            (path / "curriculum.json").write_text(json.dumps(states))


def env_kwargs_for(cfg: TrainConfig) -> dict[str, Any]:
    if cfg.env_id != "HomeStride-v0":
        return {}
    import robot_learning.envs.command  # noqa: F401  (registers HomeStride-v0)

    kwargs = dict(cfg.env_kwargs)
    # Every environment runs its own curriculum and only sees 1 / n_envs of the steps, so its
    # per-stage step budget is sized on its own share. Unchanged for n_envs = 1.
    kwargs.setdefault("total_timesteps", cfg.total_timesteps // cfg.n_envs)
    return kwargs


def build_vec_env(cfg: TrainConfig, seed: int):
    vec_cls = SubprocVecEnv if cfg.n_envs > 1 and cfg.vec_env == "subproc" else DummyVecEnv
    venv = make_vec_env(
        cfg.env_id,
        n_envs=cfg.n_envs,
        seed=seed,
        vec_env_cls=vec_cls,
        env_kwargs=env_kwargs_for(cfg),
    )
    if cfg.normalize_obs or cfg.normalize_reward:
        venv = VecNormalize(
            venv,
            norm_obs=cfg.normalize_obs,
            norm_reward=cfg.normalize_reward,
            gamma=cfg.ppo.gamma,
            clip_obs=10.0,
        )
    return venv


def build_model(cfg: TrainConfig, venv) -> PPO:
    p = cfg.ppo
    policy_kwargs = {
        "net_arch": {"pi": list(p.net_arch), "vf": list(p.net_arch)},
        "log_std_init": p.log_std_init,
        "activation_fn": torch.nn.Tanh,
    }
    return PPO(
        "MlpPolicy",
        venv,
        learning_rate=p.learning_rate,
        n_steps=p.n_steps,
        batch_size=p.batch_size,
        n_epochs=p.n_epochs,
        gamma=p.gamma,
        gae_lambda=p.gae_lambda,
        clip_range=p.clip_range,
        ent_coef=p.ent_coef,
        vf_coef=p.vf_coef,
        max_grad_norm=p.max_grad_norm,
        target_kl=p.target_kl,
        policy_kwargs=policy_kwargs,
        seed=cfg.seed,
        device="cpu",
        verbose=0,
    )


def _init_from(cfg: TrainConfig, venv, ckpt: Path):
    """Load a finished run's final checkpoint as the starting point of a fine-tuning run.

    The step counter restarts at zero (the new run counts its own steps); the observation
    normaliser keeps updating from the loaded statistics; every environment starts at the
    curriculum state the source run ended in.
    """
    if not (ckpt / "model.zip").exists():
        raise FileNotFoundError(f"init_from: {ckpt} has no model.zip")
    if isinstance(venv, VecNormalize) and (ckpt / "vecnormalize.pkl").exists():
        venv = VecNormalize.load(str(ckpt / "vecnormalize.pkl"), venv.venv)
        venv.training = True
    model = PPO.load(ckpt / "model.zip", env=venv, device="cpu")
    model.num_timesteps = 0
    model._num_timesteps_at_start = 0
    # carry on at the source run's last (KL-adapted) rate rather than jumping back to the start
    source_state = ckpt.parent / "state.json"
    lr = cfg.ppo.learning_rate
    if source_state.exists():
        lr = float(json.loads(source_state.read_text()).get("learning_rate", lr))
    set_learning_rate(model, lr)
    cur = ckpt / "curriculum.json"
    if cur.exists():
        states = json.loads(cur.read_text())
        for i in range(venv.num_envs):
            venv.env_method("set_curriculum_state", states[i % len(states)], indices=[i])
    return model, venv


@dataclass
class TrainResult:
    run_id: str
    run_dir: Path
    timesteps: int
    wall_time_s: float
    budget_hit: bool
    finished: bool
    sessions: int


def _load_state(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "state.json"
    return json.loads(path.read_text()) if path.exists() else {}


def train(
    cfg: TrainConfig,
    runs_root: str | Path,
    run_id: str,
    session_budget_s: float | None = None,
    stop_at_timesteps: int | None = None,
) -> TrainResult:
    """Train, or resume, a run.

    Training proceeds one PPO iteration (n_steps x n_envs environment steps plus the update) at
    a time. ``session_budget_s`` caps this invocation only: when the next iteration would not
    fit, the run saves ``latest/`` and returns, and calling ``train`` again picks up from there
    with the same normaliser statistics, optimiser state, curriculum stage and step count. This
    is how long runs survive machines that stop background jobs. ``cfg.wall_clock_budget_s``
    caps the whole run. ``stop_at_timesteps`` pauses the run early (the sweep agent grows runs
    round by round); the run only counts as finished at ``cfg.total_timesteps``.
    """
    torch.set_num_threads(cfg.torch_threads)
    run_dir = Path(runs_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    state = _load_state(run_dir)
    if state.get("finished"):
        return TrainResult(
            run_id,
            run_dir,
            state["timesteps"],
            state["wall_time_s"],
            state.get("budget_hit", False),
            True,
            state.get("sessions", 0),
        )
    meta = {
        "run_id": run_id,
        "config": cfg.to_dict(),
        "config_hash": cfg.config_hash(),
        "source_hash": source_hash(),
        "versions": library_versions(),
        "hardware": hardware_summary(),
    }
    if state and state.get("config_hash") != meta["config_hash"]:
        raise ValueError(f"{run_id}: config changed since the run started; use a new run name")
    con = telemetry.connect(run_dir / "telemetry.duckdb")
    venv = build_vec_env(cfg, cfg.seed + 1000 * state.get("sessions", 0))
    latest = run_dir / "latest"
    if state:
        dropped = telemetry.truncate_after(con, run_id, int(state["timesteps"]))
        if dropped:
            print(f"{run_id}: dropped {dropped} telemetry rows logged after the last checkpoint")
        if isinstance(venv, VecNormalize):
            venv = VecNormalize.load(str(latest / "vecnormalize.pkl"), venv.venv)
        model = PPO.load(latest / "model.zip", env=venv, device="cpu")
        cur = latest / "curriculum.json"
        if cur.exists():
            for i, st in enumerate(json.loads(cur.read_text())):
                venv.env_method("set_curriculum_state", st, indices=[i])
        ep_path = latest / "ep_info.json"
        if ep_path.exists():
            from collections import deque

            model.ep_info_buffer = deque(
                json.loads(ep_path.read_text()), maxlen=model._stats_window_size
            )
    else:
        (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
        telemetry.start_run(
            con,
            run_id,
            kind="ppo",
            policy=cfg.name,
            env_id=cfg.env_id,
            seed=cfg.seed,
            config_hash=meta["config_hash"],
            config=meta["config"],
            versions=meta["versions"],
            hardware=meta["hardware"],
        )
        if cfg.init_from:
            source = Path(runs_root) / cfg.init_from.format(seed=cfg.seed)
            model, venv = _init_from(cfg, venv, source / "final")
        else:
            model = build_model(cfg, venv)
    # One logger for the whole session. Without this every learn() call configures a fresh
    # logger and the train/* statistics of the update are lost (they were, in the first runs).
    model.set_logger(configure_logger(None, []))
    prior_wall = float(state.get("wall_time_s", 0.0))
    callback = TelemetryCallback(
        con, run_id, run_dir, cfg.checkpoint_every, cfg.wall_clock_budget_s
    )
    # Shift the clock so elapsed time (telemetry and the run budget) is cumulative over
    # sessions. The budget is therefore the whole-run budget, not what is left of it.
    callback.t0 -= prior_wall
    callback.next_ckpt = (
        int(model.num_timesteps) // cfg.checkpoint_every + 1
    ) * cfg.checkpoint_every
    if cfg.ppo.kl_adaptive_target is not None and "learning_rate" in state:
        set_learning_rate(model, float(state["learning_rate"]))
    iter_steps = cfg.ppo.n_steps * cfg.n_envs
    t0 = time.perf_counter()
    iter_times: list[float] = []
    target = cfg.total_timesteps
    if stop_at_timesteps is not None:
        target = min(target, stop_at_timesteps)
    while model.num_timesteps < target and not callback.budget_hit:
        if session_budget_s is not None and iter_times:
            elapsed = time.perf_counter() - t0
            if elapsed + 1.3 * max(iter_times[-3:]) > session_budget_s:
                break
        it0 = time.perf_counter()
        model.learn(
            total_timesteps=iter_steps,
            callback=callback,
            reset_num_timesteps=False,
            progress_bar=False,
        )
        if not callback.budget_hit:
            callback.log_iteration()
            if cfg.ppo.kl_adaptive_target is not None:
                kl = model.logger.name_to_value.get("train/approx_kl")
                set_learning_rate(model, adapt_learning_rate(current_lr(model), kl, cfg.ppo))
        iter_times.append(time.perf_counter() - it0)
    session_wall = time.perf_counter() - t0
    wall = prior_wall + session_wall
    finished = model.num_timesteps >= cfg.total_timesteps or callback.budget_hit
    save_checkpoint(model, latest)
    episodes = [{k: float(v) for k, v in e.items()} for e in (model.ep_info_buffer or [])]
    (latest / "ep_info.json").write_text(json.dumps(episodes))
    if finished:
        save_checkpoint(model, run_dir / "final")
        status = "budget_stopped" if callback.budget_hit else "finished"
        telemetry.finish_run(
            con, run_id, total_timesteps=int(model.num_timesteps), wall_time_s=wall, status=status
        )
    con.close()
    venv.close()
    new_state = {
        "config_hash": meta["config_hash"],
        "timesteps": int(model.num_timesteps),
        "wall_time_s": wall,
        "sessions": int(state.get("sessions", 0)) + 1,
        "finished": bool(finished),
        "budget_hit": bool(callback.budget_hit),
        "learning_rate": current_lr(model),
    }
    (run_dir / "state.json").write_text(json.dumps(new_state, indent=2))
    return TrainResult(
        run_id,
        run_dir,
        int(model.num_timesteps),
        wall,
        callback.budget_hit,
        bool(finished),
        new_state["sessions"],
    )


class LoadedPPO:
    """A trained actor plus its frozen observation normalisation, usable as a policy callable."""

    name = "ppo"

    def __init__(self, checkpoint_dir: str | Path):
        checkpoint_dir = Path(checkpoint_dir)
        self.model = PPO.load(checkpoint_dir / "model.zip", device="cpu")
        self.obs_rms = None
        self.clip_obs, self.epsilon = 10.0, 1e-8
        vn = checkpoint_dir / "vecnormalize.pkl"
        if vn.exists():
            import pickle

            with open(vn, "rb") as fh:
                norm = pickle.load(fh)
            if norm.norm_obs:
                self.obs_rms = norm.obs_rms
                self.clip_obs, self.epsilon = norm.clip_obs, norm.epsilon

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_rms is None:
            return obs
        z = (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon)
        return np.clip(z, -self.clip_obs, self.clip_obs)

    def reset(self, env, seed: int) -> None:
        pass

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        action, _ = self.model.predict(self.normalize(obs), deterministic=True)
        return action
