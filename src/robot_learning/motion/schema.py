"""Versioned motion episode schema, stored as one HDF5 file per episode.

An episode is everything the retargeting and learning steps need about one recorded or
synthesised motion, with its provenance attached so that a clip can always be traced back to a
licence, a performer and a split:

    identity     episode_id, source, licence, consent, subject_id, session_id, split
    timing       time (s, float64, one per frame), frame_rate_hz (the declared rate)
    frames       coordinate_system (up axis, forward axis, handedness, length unit)
    skeleton     joint_names, parents (index, -1 for the root), offsets (rest offsets, length unit)
    motion       root_pos (N, 3), root_quat (N, 4, w x y z), joint_quat (N, J, 4, local rotations)
    masks        valid (N, J) bool: False where a value is missing or was rejected
    optional     camera_frames (N,) int, object_pose (N, 7), contacts (N, C) bool, actions (N, A)
    history      cleaning_log (JSON list of applied operations), parent_id, schema_version

Positions are in ``coordinate_system["length_unit"]`` until a cleaning step converts them; the
retargeting code only accepts metres, Z up. Quaternions are MuJoCo order (w, x, y, z).

The metadata block is validated with a JSON Schema (``METADATA_SCHEMA``) on write and on read,
and array shapes are checked against each other. Version 1.0.0 is the first published version;
``migrate`` upgrades the 0.9 layout used in early tests (single ``quat`` array with the root as
joint 0) so old files keep loading.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import jsonschema
import numpy as np

SCHEMA_VERSION = "1.0.0"
SPLITS = ("train", "dev", "test", "unassigned")

METADATA_SCHEMA = {
    "type": "object",
    "required": [
        "schema_version",
        "episode_id",
        "source",
        "licence",
        "consent",
        "subject_id",
        "session_id",
        "split",
        "frame_rate_hz",
        "coordinate_system",
        "joint_names",
        "parents",
    ],
    "properties": {
        "schema_version": {"type": "string", "pattern": r"^\d+\.\d+\.\d+$"},
        "episode_id": {"type": "string", "minLength": 1},
        "source": {"type": "string", "minLength": 1},
        "licence": {"type": "string", "minLength": 1},
        "consent": {"type": "string", "minLength": 1},
        "subject_id": {"type": "string", "minLength": 1},
        "session_id": {"type": "string", "minLength": 1},
        "split": {"enum": list(SPLITS)},
        "frame_rate_hz": {"type": "number", "exclusiveMinimum": 0},
        "coordinate_system": {
            "type": "object",
            "required": ["up", "forward", "handedness", "length_unit"],
            "properties": {
                "up": {"enum": ["x", "y", "z"]},
                "forward": {"enum": ["x", "y", "z", "-x", "-y", "-z"]},
                "handedness": {"enum": ["right", "left"]},
                "length_unit": {"type": "string"},
            },
        },
        "joint_names": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "parents": {"type": "array", "items": {"type": "integer", "minimum": -1}},
        "parent_id": {"type": ["string", "null"]},
        "description": {"type": "string"},
        "cleaning_log": {"type": "array"},
    },
}


@dataclass
class Episode:
    episode_id: str
    source: str
    licence: str
    consent: str
    subject_id: str
    session_id: str
    split: str
    time: np.ndarray  # (N,) seconds
    frame_rate_hz: float
    coordinate_system: dict
    joint_names: list[str]
    parents: list[int]
    offsets: np.ndarray  # (J, 3)
    root_pos: np.ndarray  # (N, 3)
    root_quat: np.ndarray  # (N, 4)
    joint_quat: np.ndarray  # (N, J, 4) local rotations, the root's entry is identity
    valid: np.ndarray | None = None  # (N, J) bool
    camera_frames: np.ndarray | None = None
    object_pose: np.ndarray | None = None
    contacts: np.ndarray | None = None
    actions: np.ndarray | None = None
    description: str = ""
    parent_id: str | None = None
    cleaning_log: list = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        if self.valid is None:
            self.valid = np.ones(self.joint_quat.shape[:2], dtype=bool)

    @property
    def n_frames(self) -> int:
        return int(self.time.shape[0])

    @property
    def n_joints(self) -> int:
        return len(self.joint_names)

    def metadata(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "source": self.source,
            "licence": self.licence,
            "consent": self.consent,
            "subject_id": self.subject_id,
            "session_id": self.session_id,
            "split": self.split,
            "frame_rate_hz": float(self.frame_rate_hz),
            "coordinate_system": dict(self.coordinate_system),
            "joint_names": list(self.joint_names),
            "parents": [int(p) for p in self.parents],
            "parent_id": self.parent_id,
            "description": self.description,
            "cleaning_log": list(self.cleaning_log),
        }

    def copy(self, **changes) -> Episode:
        kw = {}
        for k in self.__dataclass_fields__:
            v = getattr(self, k)
            if isinstance(v, np.ndarray):
                v = v.copy()
            elif isinstance(v, (list, dict)):
                v = json.loads(json.dumps(v))
            kw[k] = v
        kw.update(changes)
        return Episode(**kw)

    def content_hash(self) -> str:
        """SHA-256 over the arrays and the metadata (cleaning log excluded)."""
        h = hashlib.sha256()
        meta = self.metadata()
        meta.pop("cleaning_log")
        h.update(json.dumps(meta, sort_keys=True).encode())
        for name in ARRAYS:
            v = getattr(self, name)
            if v is not None:
                h.update(name.encode())
                h.update(np.ascontiguousarray(v).tobytes())
        return h.hexdigest()


ARRAYS = (
    "time",
    "offsets",
    "root_pos",
    "root_quat",
    "joint_quat",
    "valid",
    "camera_frames",
    "object_pose",
    "contacts",
    "actions",
)


class SchemaError(ValueError):
    pass


def check(ep: Episode) -> None:
    """Raise ``SchemaError`` when metadata or array shapes break the schema."""
    try:
        jsonschema.validate(ep.metadata(), METADATA_SCHEMA)
    except jsonschema.ValidationError as exc:
        raise SchemaError(f"metadata: {exc.message}") from exc
    n, j = ep.n_frames, ep.n_joints
    expect = {
        "time": (n,),
        "offsets": (j, 3),
        "root_pos": (n, 3),
        "root_quat": (n, 4),
        "joint_quat": (n, j, 4),
        "valid": (n, j),
    }
    for name, shape in expect.items():
        got = getattr(ep, name).shape
        if got != shape:
            raise SchemaError(f"{name} has shape {got}, expected {shape}")
    if len(ep.parents) != j:
        raise SchemaError("parents and joint_names differ in length")
    for k, p in enumerate(ep.parents):
        if p >= k:
            raise SchemaError(f"joint {ep.joint_names[k]} has parent {p}; parents must come first")
    if ep.parents[0] != -1:
        raise SchemaError("joint 0 must be the root (parent -1)")
    for name in ("camera_frames", "object_pose", "contacts", "actions"):
        v = getattr(ep, name)
        if v is not None and v.shape[0] != n:
            raise SchemaError(f"{name} has {v.shape[0]} rows for {n} frames")
    if ep.object_pose is not None and ep.object_pose.shape[1] != 7:
        raise SchemaError("object_pose rows are position (3) then quaternion (4)")


def save(ep: Episode, path: Path) -> Path:
    check(ep)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["schema_version"] = ep.schema_version
        f.attrs["metadata"] = json.dumps(ep.metadata())
        f.attrs["content_sha256"] = ep.content_hash()
        for name in ARRAYS:
            v = getattr(ep, name)
            if v is not None:
                f.create_dataset(name, data=v, compression="gzip", compression_opts=4)
    return path


def load(path: Path) -> Episode:
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs["metadata"])
        arrays = {k: f[k][()] for k in f}
        stored_hash = f.attrs.get("content_sha256")
    meta, arrays = migrate(meta, arrays)
    ep = Episode(
        **{k: meta[k] for k in METADATA_SCHEMA["required"]},
        **arrays,
        description=meta.get("description", ""),
        parent_id=meta.get("parent_id"),
        cleaning_log=meta.get("cleaning_log", []),
    )
    check(ep)
    fresh = meta["schema_version"] == SCHEMA_VERSION and not meta.get("_migrated")
    if stored_hash and fresh and ep.content_hash() != stored_hash:
        raise SchemaError(f"{path}: content hash mismatch")
    return ep


def migrate(meta: dict, arrays: dict) -> tuple[dict, dict]:
    """Upgrade older layouts to the current version (0.9 -> 1.0)."""
    version = meta.get("schema_version", "0.9.0")
    if version.startswith("0.9"):
        quat = arrays.pop("quat")  # (N, J, 4) with the root's global rotation at joint 0
        arrays["root_quat"] = quat[:, 0].copy()
        jq = quat.copy()
        jq[:, 0] = [1.0, 0.0, 0.0, 0.0]
        arrays["joint_quat"] = jq
        meta = dict(meta)
        meta.setdefault("consent", "not recorded (0.9 files had no consent field)")
        meta["schema_version"] = SCHEMA_VERSION
        meta["_migrated"] = True
    meta = {k: v for k, v in meta.items() if k != "_migrated"} | (
        {"_migrated": True} if meta.get("_migrated") else {}
    )
    return meta, arrays
