"""Recorded human motion: 41 CMU Graphics Lab clips (BVH conversion), fetched on demand.

The CMU Graphics Lab Motion Capture Database (http://mocap.cs.cmu.edu) may be used freely,
including in commercial products, but not resold as data; the BVH conversion by Bruce Hahne
carries the same terms. The files are fetched from a GitHub mirror at a pinned commit into
``third_party/cmu-mocap`` (gitignored), every file is checked against the SHA-256 recorded in
``data/cmu_manifest.json``, and nothing from them is committed except derived numbers.

Splits are by performer, fixed before any augmentation or tuning:

    train  subjects 02, 07, 16, 70   walking, carrying a suitcase, bending and lifting
    dev    subjects 15, 64           leaning and reaching, picking up a ball
    test   subjects 08, 26, 69       walking, bend-and-lift, walk-pick-carry-place

The database records one capture session per subject as far as its index says, so session_id
is the subject id; the split never puts one performer in two splits.

    python -m robot_learning.motion.cmu fetch     # sparse checkout of the 41 files
    python -m robot_learning.motion.cmu verify    # hashes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from .human import bvh_to_episode
from .schema import Episode

MIRROR_URL = "https://github.com/una-dinosauria/cmu-mocap"
MIRROR_COMMIT = "09a07f54f3bbb58797325f009282d0b2048a2871"
DEST = Path("third_party/cmu-mocap")
MANIFEST = Path(__file__).resolve().parent / "data" / "cmu_manifest.json"
LICENCE = (
    "CMU Graphics Lab Motion Capture Database: free to use, including commercially; "
    "the data itself may not be resold. BVH conversion by Bruce Hahne, same terms."
)
CONSENT = "public research database; performers recorded by CMU for open release, no identity data"
SPLIT = {
    "02": "train",
    "07": "train",
    "16": "train",
    "70": "train",
    "15": "dev",
    "64": "dev",
    "08": "test",
    "26": "test",
    "69": "test",
}
CLIPS = {
    "02_01": "walk",
    "02_02": "walk",
    "02_06": "bend over, scoop up, rise, lift arm",
    "07_01": "walk",
    "07_02": "walk",
    "07_03": "walk",
    "07_04": "slow walk",
    "07_05": "slow walk",
    "07_06": "walk",
    "08_01": "walk",
    "08_02": "walk",
    "08_03": "walk",
    "08_04": "slow walk",
    "08_05": "walk/stride",
    "15_01": "walk/wander",
    "15_06": "lean forward, reach for",
    "15_07": "lean forward, tiptoe, reach for",
    "16_15": "walk",
    "16_16": "walk",
    "16_17": "walk, 90-degree left turn",
    "16_21": "walk",
    "26_09": "bend, pick up",
    "26_10": "bend, lift",
    "26_11": "bend, lift",
    "64_26": "picking up ball",
    "64_27": "picking up ball",
    "64_28": "picking up ball",
    "64_29": "picking up ball",
    "64_30": "picking up ball",
    "69_68": "walk forward and pick up object, set down object",
    "69_69": "walk forward and pick up object, carry back object",
    "69_70": "walk up to object, squat, pick up object, set down in another place",
    "69_71": "walk up to object, squat, pick up object, set down in another place",
    "69_72": "walk up to object, pick up object, set down in another place",
    "69_73": "walk up to object, lean over, pick up object, set down in another place",
    "69_74": "walk up to object, lean over, pick up object, set down in another place",
    "69_75": "walk up to object, squat, pick up object, set down in another place",
    "70_01": "carry 5.5 lb suitcase",
    "70_02": "carry 5.5 lb suitcase",
    "70_03": "carry 19.5 lb suitcase",
    "70_04": "carry 19.5 lb suitcase",
}
MAX_SECONDS = 20.0  # longer clips are cut to their first 20 s after the T-pose frame


def rel_path(clip: str) -> str:
    return f"data/0{clip[:2]}/{clip}.bvh"


def fetch(dest: Path = DEST) -> Path:
    dest = Path(dest)
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "-q", "--filter=blob:none", "--no-checkout", MIRROR_URL, str(dest)],
            check=True,
        )
    files = [rel_path(c) for c in CLIPS] + ["READMEFIRST.txt"]
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "-q", MIRROR_COMMIT, "--", *files], check=True
    )
    return dest


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(dest: Path = DEST) -> dict:
    manifest = {
        "mirror": MIRROR_URL,
        "commit": MIRROR_COMMIT,
        "licence": LICENCE,
        "files": {rel_path(c): sha256(dest / rel_path(c)) for c in CLIPS},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(dest: Path = DEST) -> dict[str, str]:
    want = json.loads(MANIFEST.read_text())["files"]
    bad = {f: "missing" for f in want if not (dest / f).exists()}
    bad |= {
        f: "hash mismatch" for f, h in want.items() if (dest / f).exists() and sha256(dest / f) != h
    }
    if bad:
        raise RuntimeError(f"CMU files failed verification: {bad}")
    return want


def load_clip(clip: str, dest: Path = DEST) -> Episode:
    subject = clip[:2]
    return bvh_to_episode(
        Path(dest) / rel_path(clip),
        episode_id=f"cmu-{clip}",
        subject_id=f"cmu{subject}",
        session_id=f"cmu{subject}",
        source=f"CMU mocap {clip} via {MIRROR_URL}@{MIRROR_COMMIT[:8]}",
        licence=LICENCE,
        consent=CONSENT,
        length_unit="cmu_bvh_unit",
        split=SPLIT[subject],
        skip_frames=1,  # frame 0 of every file is the T pose added by the conversion
        max_seconds=MAX_SECONDS,
        description=CLIPS[clip],
    )


def load_split(split: str, dest: Path = DEST) -> list[Episode]:
    return [load_clip(c, dest) for c in CLIPS if SPLIT[c[:2]] == split]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.motion.cmu")
    ap.add_argument("cmd", choices=["fetch", "verify", "manifest"])
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        fetch()
        verify()
        print(f"fetched and verified {len(CLIPS)} clips into {DEST}")
    elif args.cmd == "verify":
        print(f"{len(verify())} files verified")
    else:
        print(json.dumps(write_manifest(), indent=2)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
