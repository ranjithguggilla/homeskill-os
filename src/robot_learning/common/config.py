"""Run configuration: one YAML file per run family under configs/{smoke,cpu,gpu}."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PPOParams:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: list[int] = field(default_factory=lambda: [256, 256])
    log_std_init: float = -1.0
    target_kl: float | None = None  # stop the epoch loop early when approx KL passes 1.5x this
    # KL-adaptive learning rate (step three): after every update the rate is divided by 1.5
    # when approx KL > 2 x target and multiplied by 1.5 when it is < target / 2, kept inside
    # [lr_min, lr_max]. None keeps the fixed rate of steps one and two.
    kl_adaptive_target: float | None = None
    lr_min: float = 1e-5
    lr_max: float = 1e-3


@dataclass
class TrainConfig:
    name: str
    env_id: str = "Humanoid-v5"
    algo: str = "ppo"
    total_timesteps: int = 1_000_000
    n_envs: int = 1
    # How n_envs > 1 environments are stepped: "subproc" (one process per env, the default
    # since step one) or "dummy" (all envs in the training process, stepped in turn, with one
    # batched policy call per step). Step four measures both.
    vec_env: str = "subproc"
    seed: int = 0
    normalize_obs: bool = True
    normalize_reward: bool = True
    checkpoint_every: int = 100_000
    wall_clock_budget_s: float = 3600.0
    torch_threads: int = 1
    eval_suite: str = "nominal"
    # Fine-tuning (step four): start from this run's final checkpoint (weights, optimiser,
    # observation normaliser and curriculum) instead of a fresh network. None trains from scratch.
    # ``{seed}`` in the name is replaced by the run's seed (one source run per seed).
    init_from: str | None = None
    # HomeStride-v0 only: mode (unified curriculum or a skill name), reward weight overrides,
    # episode length. Empty for the stock Humanoid-v5 runs.
    env_kwargs: dict[str, Any] = field(default_factory=dict)
    ppo: PPOParams = field(default_factory=PPOParams)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        """Hash of everything except the seed, so seeds of one experiment share a hash."""
        payload = self.to_dict()
        payload.pop("seed")
        if not payload.get("env_kwargs"):
            payload.pop("env_kwargs")  # keeps step-one hashes unchanged
        if payload.get("init_from") is None:
            payload.pop("init_from")  # keeps earlier hashes unchanged
        if payload.get("vec_env") == "subproc":
            payload.pop("vec_env")  # keeps step-one to step-three hashes unchanged
        if payload["ppo"].get("target_kl") is None:
            payload["ppo"].pop("target_kl")
        if payload["ppo"].get("kl_adaptive_target") is None:
            # keeps step-one and step-two hashes unchanged
            for key in ("kl_adaptive_target", "lr_min", "lr_max"):
                payload["ppo"].pop(key)
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def load_config(path: str | Path, **overrides: Any) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or "name" not in raw:
        raise ValueError(f"{path}: config must be a mapping with a 'name' key")
    ppo_raw = raw.pop("ppo", {}) or {}
    unknown = set(ppo_raw) - set(PPOParams.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{path}: unknown ppo keys {sorted(unknown)}")
    unknown = set(raw) - set(TrainConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    cfg = TrainConfig(**raw, ppo=PPOParams(**ppo_raw))
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    if cfg.total_timesteps <= 0 or cfg.n_envs <= 0:
        raise ValueError("total_timesteps and n_envs must be positive")
    if cfg.vec_env not in ("subproc", "dummy"):
        raise ValueError(f"{path}: vec_env must be 'subproc' or 'dummy'")
    return cfg
