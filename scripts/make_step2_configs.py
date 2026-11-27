"""Write the step-two run configs once the PPO update size is chosen.

    python scripts/make_step2_configs.py --update b

The update-size study (configs/cpu/hs_update_{a,b,c}.yaml) picks the PPO settings; this copies
them into the sweep base and the unified/per-skill configs so every later run shares them.
Budgets: the unified policy gets 921,600 steps per seed; each of the three per-skill policies
gets a third of that (307,200), so the separate set costs the same 921,600 steps per seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

UNIFIED_STEPS = 921_600
SKILL_STEPS = UNIFIED_STEPS // 3
SWEEP_STEPS = 61_440  # overwritten per run by the lab's train tool

HEADERS = {
    "hs_sweep_base": "Base config for the reward sweeps (agent and grid): commands 0 or 0.5 m/s.\n"
    "# The lab's train tool sets name, total_timesteps and reward weights per run.",
    "hs_unified": "One command-conditioned policy trained through the five-stage curriculum\n"
    "# (stand, slow walk, command changes, faster, rough ground with pushes).",
    "hs_skill_stand": "Separate per-skill policy: command 0 only (a third of the unified budget).",
    "hs_skill_walk05": "Separate per-skill policy: 0.5 m/s only (a third of the unified budget).",
    "hs_skill_walk10": "Separate per-skill policy: 1.0 m/s only (a third of the unified budget).",
}
MODES = {
    "hs_sweep_base": ("mixed_slow", SWEEP_STEPS),
    "hs_unified": ("unified", UNIFIED_STEPS),
    "hs_skill_stand": ("stand", SKILL_STEPS),
    "hs_skill_walk05": ("walk_0.5", SKILL_STEPS),
    "hs_skill_walk10": ("walk_1.0", SKILL_STEPS),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", choices=["a", "b", "c"], required=True)
    ap.add_argument("--out", default="configs/cpu")
    args = ap.parse_args(argv)
    src = yaml.safe_load(Path(f"configs/cpu/hs_update_{args.update}.yaml").read_text())
    for name, (mode, steps) in MODES.items():
        cfg = {
            "name": name,
            "env_id": "HomeStride-v0",
            "total_timesteps": steps,
            "n_envs": 1,
            "checkpoint_every": 102_400 if steps > SWEEP_STEPS else 20_480,
            "wall_clock_budget_s": int(steps / 100) + 600,  # hard stop at 100 steps/s
            "torch_threads": 1,
            "eval_suite": "heldout",
            "env_kwargs": {"mode": mode},
            "ppo": src["ppo"],
        }
        text = f"# {HEADERS[name]}\n# PPO settings from hs_update_{args.update}.\n"
        text += yaml.safe_dump(cfg, sort_keys=False)
        Path(args.out, f"{name}.yaml").write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
