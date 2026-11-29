"""Provenance: code commit, source and asset hashes, library versions, hardware."""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import platform
import subprocess
from pathlib import Path

PACKAGES = (
    "numpy",
    "torch",
    "gymnasium",
    "mujoco",
    "stable-baselines3",
    "duckdb",
    "pandas",
    "fastmcp",
    "opensimplex",
    "pin",
    "rank-bm25",
    "faiss-cpu",
)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hash(root: str | Path | None = None) -> str:
    """Hash of every .py file in the package, independent of git."""
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def code_commit() -> str:
    """Current git commit, or an empty string when the tree is not a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = ""
    return versions


def hardware_summary() -> str:
    mem_gb = ""
    try:
        pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        mem_gb = f"{pages / 2**30:.1f}GB"
    except (ValueError, OSError, AttributeError):
        pass
    return f"{platform.machine()} {os.cpu_count()}cpu {mem_gb} {platform.system()}".strip()
