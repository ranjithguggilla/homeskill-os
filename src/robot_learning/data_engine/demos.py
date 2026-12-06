"""Demonstration files from the scripted carry expert: HDF5 arrays plus validated metadata.

One file per episode. Arrays are per control step (20 ms): time, phase id, robot qpos (50) and
qvel (49) from the simulator, box pose (7), commanded actuator targets (43, the action labels),
sensed hand contact forces (2), the pelvis assist wrench (6) and the palm targets (6). Metadata
is checked against ``DEMO_SCHEMA`` with jsonschema before writing and after reading. Only
successful episodes count as valid labels; failed ones are kept and marked so a learner can
use or skip them knowingly.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import h5py
import jsonschema
import numpy as np

DEMO_VERSION = "1.0.0"
DEMO_SCHEMA = {
    "type": "object",
    "required": [
        "demo_version",
        "episode_id",
        "source",
        "licence",
        "scenario",
        "task_spec",
        "success",
        "failure",
        "assist_cap",
        "control_dt_s",
        "fields",
        "privileged",
    ],
    "properties": {
        "demo_version": {"type": "string", "pattern": r"^\d+\.\d+\.\d+$"},
        "episode_id": {"type": "string", "minLength": 1},
        "source": {"const": "scripted_expert"},
        "licence": {"type": "string"},
        "scenario": {"type": "object", "required": ["seed", "band", "box_mass"]},
        "task_spec": {
            "type": "object",
            "required": ["destination", "placement", "speed", "finish"],
        },
        "success": {"type": "boolean"},
        "failure": {"type": "string"},
        "assist_cap": {"type": "number", "minimum": 0},
        "control_dt_s": {"type": "number", "exclusiveMinimum": 0},
        "fields": {"type": "object"},
        "privileged": {"type": "array", "items": {"type": "string"}},
    },
}
SHAPES = {
    "time": 1,
    "phase": 1,
    "qpos": 50,
    "qvel": 49,
    "box_pose": 7,
    "ctrl": 43,
    "hand_force": 2,
    "assist": 6,
    "hand_targets": 6,
}


def content_hash(arrays: dict[str, np.ndarray], meta: dict) -> str:
    h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return h.hexdigest()


def check_arrays(arrays: dict[str, np.ndarray]) -> None:
    n = None
    for k, width in SHAPES.items():
        if k not in arrays:
            raise ValueError(f"missing array {k}")
        a = arrays[k]
        if a.ndim != 2 or a.shape[1] != width:
            raise ValueError(f"{k}: shape {a.shape}, want (N, {width})")
        n = a.shape[0] if n is None else n
        if a.shape[0] != n:
            raise ValueError(f"{k}: {a.shape[0]} rows, others have {n}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
    if np.any(np.diff(arrays["time"][:, 0]) <= 0):
        raise ValueError("time is not strictly increasing")


def save_demo(path: Path, rec, sc, spec, result) -> Path:
    arrays = rec.arrays()
    check_arrays(arrays)
    meta = {
        "demo_version": DEMO_VERSION,
        "episode_id": f"carry-{sc.seed}",
        "source": "scripted_expert",
        "licence": "MIT (generated in simulation by this repository)",
        "scenario": sc.to_dict(),
        "task_spec": asdict(spec),
        "success": bool(result.success),
        "failure": result.failure,
        "assist_cap": float(result.assist_cap),
        "control_dt_s": 0.02,
        "fields": {k: f"(N, {w})" for k, w in SHAPES.items()},
        "privileged": ["qpos", "qvel", "box_pose", "assist"],
    }
    jsonschema.validate(meta, DEMO_SCHEMA)
    meta["content_sha256"] = content_hash(arrays, {k: v for k, v in meta.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps(meta)
        for k, a in arrays.items():
            f.create_dataset(k, data=a, compression="gzip", compression_opts=4)
    return path


def load_demo(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs["metadata"])
        arrays = {k: f[k][()] for k in f}
    jsonschema.validate(meta, DEMO_SCHEMA)
    check_arrays(arrays)
    want = meta.pop("content_sha256")
    if content_hash(arrays, meta) != want:
        raise ValueError(f"{path}: content hash mismatch")
    meta["content_sha256"] = want
    return meta, arrays


def manifest(paths: list[Path]) -> dict:
    """Counts and hashes over a set of demo files (the committed record of the label set)."""
    rows = []
    for p in sorted(paths):
        meta, arrays = load_demo(p)
        rows.append(
            {
                "episode_id": meta["episode_id"],
                "success": meta["success"],
                "failure": meta["failure"],
                "steps": int(arrays["time"].shape[0]),
                "task_spec": meta["task_spec"],
                "sha256": meta["content_sha256"],
            }
        )
    ok = [r for r in rows if r["success"]]
    return {
        "demo_version": DEMO_VERSION,
        "episodes": len(rows),
        "valid_label_episodes": len(ok),
        "valid_label_steps": int(sum(r["steps"] for r in ok)),
        "rows": rows,
    }
