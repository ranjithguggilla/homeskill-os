from __future__ import annotations

import textwrap
from pathlib import Path

import pytest


@pytest.fixture
def tiny_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        textwrap.dedent("""
        name: tiny
        env_id: Humanoid-v5
        total_timesteps: 1024
        n_envs: 1
        checkpoint_every: 512
        wall_clock_budget_s: 120
        eval_suite: smoke
        ppo:
          n_steps: 256
          batch_size: 128
          n_epochs: 1
          net_arch: [16, 16]
    """)
    )
    return cfg


@pytest.fixture
def tiny_hs_config(tmp_path: Path) -> Path:
    """HomeStride unified curriculum, 1,024 steps, 16x16 network."""
    cfg = tmp_path / "tiny_hs.yaml"
    cfg.write_text(
        textwrap.dedent("""
        name: tiny_hs
        env_id: HomeStride-v0
        total_timesteps: 1024
        n_envs: 1
        checkpoint_every: 512
        wall_clock_budget_s: 120
        eval_suite: hs_smoke
        env_kwargs:
          mode: unified
          max_steps: 200
        ppo:
          n_steps: 256
          batch_size: 128
          n_epochs: 1
          net_arch: [16, 16]
          target_kl: 0.02
    """)
    )
    return cfg
