"""Export a trained HomeStride actor to ONNX with its observation normalisation frozen in.

    python -m robot_learning.export --run hs_long_kl8-s0 --format onnx
    python -m robot_learning.export --run hs_long_kl8-s0 --format onnx --parity-episodes 3

The exported graph takes the raw 64-value deployable observation (float32, batch first) and
returns the action in normalised units [-1, 1], exactly what ``LoadedPPO`` returns:

    z = clip((obs - mean) / sqrt(var + eps), -clip_obs, clip_obs)
    action = clip(actor_mean(z), -1, 1)

The value head and the action noise are left out; the deployed policy is the deterministic mean.
Next to ``policy.onnx`` the export writes ``bundle.json`` (observation layout, joint order,
action scale, control period, normalisation statistics hash, file checksum, opset, library
versions and the parity result) and ``MODEL_CARD.md``.

Parity is checked on observations from closed-loop held-out episodes driven by the PyTorch
policy (open-loop: both backends see identical inputs) and the gate is a maximum absolute action
difference of at most 1e-4 in FP32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from robot_learning.common.paths import RUNS

PARITY_GATE = 1e-4
OPSET = 17


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalisation(checkpoint: Path, obs_dim: int) -> dict[str, Any]:
    vn = checkpoint / "vecnormalize.pkl"
    if not vn.exists():
        return {
            "mean": np.zeros(obs_dim),
            "var": np.ones(obs_dim),
            "eps": 0.0,
            "clip": np.inf,
            "frozen_from": None,
        }
    with open(vn, "rb") as fh:
        norm = pickle.load(fh)
    if not norm.norm_obs:
        return {
            "mean": np.zeros(obs_dim),
            "var": np.ones(obs_dim),
            "eps": 0.0,
            "clip": np.inf,
            "frozen_from": str(vn.name),
        }
    return {
        "mean": np.asarray(norm.obs_rms.mean, dtype=np.float64),
        "var": np.asarray(norm.obs_rms.var, dtype=np.float64),
        "eps": float(norm.epsilon),
        "clip": float(norm.clip_obs),
        "frozen_from": str(vn.name),
    }


def build_module(checkpoint: Path):
    """A torch module: raw observation -> clipped deterministic action, normalisation inside."""
    import torch
    from stable_baselines3 import PPO

    model = PPO.load(checkpoint / "model.zip", device="cpu")
    policy = model.policy
    obs_dim = int(model.observation_space.shape[0])
    norm = _normalisation(checkpoint, obs_dim)
    low = torch.as_tensor(model.action_space.low, dtype=torch.float32)
    high = torch.as_tensor(model.action_space.high, dtype=torch.float32)

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.extractor = policy.mlp_extractor.policy_net
            self.action_net = policy.action_net
            self.register_buffer("mean", torch.as_tensor(norm["mean"], dtype=torch.float32))
            std = np.sqrt(norm["var"] + norm["eps"])
            self.register_buffer("inv_std", torch.as_tensor(1.0 / std, dtype=torch.float32))
            self.clip = float(min(norm["clip"], 1e30))
            self.register_buffer("low", low)
            self.register_buffer("high", high)

        def forward(self, obs):
            z = torch.clamp((obs - self.mean) * self.inv_std, -self.clip, self.clip)
            return torch.clamp(self.action_net(self.extractor(z)), self.low, self.high)

    actor = Actor().eval()
    return actor, norm, model


def export_onnx(checkpoint: Path, out_dir: Path) -> dict[str, Any]:
    import torch

    actor, norm, model = build_module(checkpoint)
    obs_dim = int(model.observation_space.shape[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "policy.onnx"
    dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
    torch.onnx.export(
        actor,
        (dummy,),
        str(path),
        input_names=["obs"],
        output_names=["action"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=4096)},),
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
    )
    import onnx

    proto = onnx.load(str(path))
    onnx.checker.check_model(proto)
    opset = max(o.version for o in proto.opset_import if o.domain in ("", "ai.onnx"))
    norm_blob = np.concatenate([norm["mean"], norm["var"], [norm["eps"], norm["clip"]]])
    return {
        "onnx_path": str(path),
        "onnx_sha256": sha256(path),
        "onnx_bytes": path.stat().st_size,
        "opset": int(opset),
        "obs_dim": obs_dim,
        "act_dim": int(model.action_space.shape[0]),
        "normalisation_sha256": hashlib.sha256(norm_blob.astype(np.float64).tobytes()).hexdigest(),
        "normalisation_clip": norm["clip"],
        "normalisation_eps": norm["eps"],
        "normalisation_frozen_from": norm["frozen_from"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint / "model.zip"),
    }


class OnnxPolicy:
    """ONNX Runtime policy with the ``policy(obs, env)`` interface used by the evaluators."""

    name = "onnx"

    def __init__(self, onnx_path: str | Path, threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def reset(self, env, seed: int) -> None:
        pass

    def batch(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run(["action"], {"obs": np.asarray(obs, dtype=np.float32)})[0]

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        return self.batch(np.asarray(obs)[None, :])[0].astype(np.float64)


class BundleMismatch(RuntimeError):
    pass


def load_bundle(export_dir: str | Path) -> OnnxPolicy:
    """Load ``policy.onnx`` only if its checksum matches the one recorded in ``bundle.json``."""
    export_dir = Path(export_dir)
    bundle = json.loads((export_dir / "bundle.json").read_text())
    actual = sha256(export_dir / "policy.onnx")
    if actual != bundle["onnx_sha256"]:
        raise BundleMismatch(
            f"{export_dir}: policy.onnx sha256 {actual[:16]} does not match the bundle"
        )
    return OnnxPolicy(export_dir / "policy.onnx")


def collect_observations(policy, scenarios: list[str], episodes: int) -> np.ndarray:
    """Observations from closed-loop held-out episodes driven by ``policy``."""
    from robot_learning.envs.command import CommandHumanoidEnv
    from robot_learning.evaluation.command_eval import build_scenario, scenario_seeds

    env = CommandHumanoidEnv(mode="scenario")
    rows = []
    for name in scenarios:
        for seed in scenario_seeds("heldout", name)[:episodes]:
            env.scenario = build_scenario(name, seed)
            obs, _ = env.reset(seed=seed)
            while True:
                rows.append(obs.copy())
                obs, _, term, trunc, _ = env.step(policy(obs, env))
                if term or trunc:
                    break
    env.close()
    return np.asarray(rows)


def parity(checkpoint: Path, onnx_path: Path, observations: np.ndarray) -> dict[str, Any]:
    """Max and p99.9 absolute action difference, PyTorch (``LoadedPPO``) vs ONNX Runtime."""
    from robot_learning.policies.ppo import LoadedPPO

    ref = LoadedPPO(checkpoint)
    onnx_pol = OnnxPolicy(onnx_path)
    torch_actions = np.stack([ref(o) for o in observations]).astype(np.float64)
    onnx_actions = onnx_pol.batch(observations.astype(np.float32)).astype(np.float64)
    diff = np.abs(torch_actions - onnx_actions)
    return {
        "observations": int(len(observations)),
        "max_abs_diff": float(diff.max()),
        "p999_abs_diff": float(np.quantile(diff, 0.999)),
        "mean_abs_diff": float(diff.mean()),
        "gate": PARITY_GATE,
        "passed": bool(diff.max() <= PARITY_GATE),
    }


MODEL_CARD = """# Model card: {run_id}

Exported HomeStride locomotion policy for the Gymnasium Humanoid-v5 body in MuJoCo. Simulation
only: validation tiers S0 to S2 at most. Not tested on any physical robot (S4 and S5: not
tested). Never send these actions to hardware without the gated backend and the checklist in
HARDWARE_TESTING.md.

## What it is

- Actor of a PPO policy ({config}), {timesteps:,} environment steps, seed {seed}.
- Input: 64 deployable observations, float32, batch first, raw (normalisation is inside the
  graph). Layout: {layout}.
- Output: 17 actions in [-1, 1], Humanoid-v5 actuator order, scaled by {action_scale} to the
  motor control range. One action every {control_dt_ms:.0f} ms.
- File: `policy.onnx`, opset {opset}, {onnx_bytes:,} bytes, sha256 `{onnx_sha256}`.
- Frozen observation normalisation: mean and variance from training, eps {eps}, clip {clip}
  (sha256 `{norm_sha}`).

## Parity

PyTorch vs ONNX Runtime on {parity_obs:,} observations from closed-loop held-out episodes: max
absolute action difference {max_diff:.2e} (gate 1e-4, {verdict}).

## Held-out results (S1, nominal dynamics, 30 episodes per scenario)

{results}

## Intended use and limits

Research and benchmarking of humanoid locomotion learning in simulation. The body has sphere
feet and no ankles; behaviour does not transfer to any real robot as is. Known weaknesses:
sensor delay (one 15 ms step on every sensor cut stand plus walk success from 76% to 16% over the
five final seeds, two steps to 0%; see reports/step4/INCIDENT_sensor_delay.md), pushes, and
dynamics outside the nominal model. Commands outside 0 to 1.5 m/s forward and +-0.5 rad/s yaw
were never trained.
"""


def _results_table(run_dir: Path) -> str:
    path = run_dir / "hs_eval_heldout.json"
    if not path.exists():
        return "Not evaluated yet."
    data = json.loads(path.read_text())
    per = data.get("scenarios", data)
    lines = ["| Scenario | Episodes | Success | Mean upright s |", "|---|---|---|---|"]
    for name, row in per.items():
        if not isinstance(row, dict) or "episodes" not in row:
            continue
        lines.append(
            f"| {name} | {row['episodes']} | {row['successes']} "
            f"({100 * row['success_rate']:.0f}%) | {row['mean_seconds']:.2f} |"
        )
    return "\n".join(lines)


def write_bundle(run_id: str, runs_root: Path, parity_episodes: int = 3) -> dict[str, Any]:
    from robot_learning.common.provenance import library_versions
    from robot_learning.envs.command import ACTION_SCALE, CONTROL_DT, OBS_LAYOUT
    from robot_learning.envs.humanoid import actuator_map
    from robot_learning.policies.ppo import LoadedPPO

    run_dir = runs_root / run_id
    checkpoint = run_dir / "final"
    out_dir = run_dir / "export"
    info = export_onnx(checkpoint, out_dir)
    obs = collect_observations(LoadedPPO(checkpoint), ["stand", "walk_0.5"], parity_episodes)
    par = parity(checkpoint, out_dir / "policy.onnx", obs)
    meta = json.loads((run_dir / "run.json").read_text())
    from robot_learning.envs.command import CommandHumanoidEnv

    env = CommandHumanoidEnv(mode="scenario")
    joints = [a.joint for a in actuator_map(env.inner)]
    env.close()
    bundle = {
        "run_id": run_id,
        "config": meta["config"]["name"],
        "config_hash": meta["config_hash"],
        "source_hash": meta.get("source_hash"),
        "seed": meta["config"]["seed"],
        "timesteps": json.loads((run_dir / "state.json").read_text())["timesteps"],
        "obs_layout": [[n, k] for n, k in OBS_LAYOUT],
        "joint_order": joints,
        "action_scale": ACTION_SCALE,
        "control_dt_s": CONTROL_DT,
        "deterministic": True,
        **info,
        "parity": par,
        "versions": library_versions(),
        "tier": "S1",
        "hardware_tested": "not tested (S4, S5)",
    }
    (out_dir / "bundle.json").write_text(json.dumps(bundle, indent=2))
    write_model_card(run_dir)
    return bundle


def write_model_card(run_dir: Path) -> Path:
    """(Re)write ``export/MODEL_CARD.md`` from ``bundle.json`` and the latest evaluation."""
    from robot_learning.envs.command import ACTION_SCALE, CONTROL_DT, OBS_LAYOUT

    out_dir = run_dir / "export"
    b = json.loads((out_dir / "bundle.json").read_text())
    par = b["parity"]
    card = MODEL_CARD.format(
        run_id=b["run_id"],
        config=b["config"],
        timesteps=b["timesteps"],
        seed=b["seed"],
        layout=", ".join(f"{n} {k}" for n, k in OBS_LAYOUT),
        action_scale=ACTION_SCALE,
        control_dt_ms=CONTROL_DT * 1000,
        opset=b["opset"],
        onnx_bytes=b["onnx_bytes"],
        onnx_sha256=b["onnx_sha256"],
        eps=b["normalisation_eps"],
        clip=b["normalisation_clip"],
        norm_sha=b["normalisation_sha256"][:16],
        parity_obs=par["observations"],
        max_diff=par["max_abs_diff"],
        verdict="passed" if par["passed"] else "FAILED",
        results=_results_table(run_dir),
    )
    path = out_dir / "MODEL_CARD.md"
    path.write_text(card)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.export", description=__doc__)
    ap.add_argument("--run", required=True, help="run id under runs/ (uses its final/ checkpoint)")
    ap.add_argument("--format", default="onnx", choices=["onnx"])
    ap.add_argument("--runs-root", default=str(RUNS))
    ap.add_argument("--parity-episodes", type=int, default=3)
    args = ap.parse_args(argv)
    bundle = write_bundle(args.run, Path(args.runs_root), args.parity_episodes)
    print(json.dumps({k: bundle[k] for k in ("run_id", "onnx_path", "parity")}, indent=2))
    return 0 if bundle["parity"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
