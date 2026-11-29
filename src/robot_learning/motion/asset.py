"""The G1 humanoid asset: pinned source, hash checks, kinematic variants and the model sheet.

The full model (meshes included, about 38 MB) is fetched from MuJoCo Menagerie at one pinned
commit into ``third_party/`` (gitignored) and every file the code reads is checked against a
SHA-256 recorded here. Two mesh-free kinematic variants derived from it are committed under
``motion/data/`` so that tests and CI run without the network: they keep every body, joint,
inertial, actuator, sensor and keyframe and drop only the mesh geoms, plus a few named sites
for the task frames used by inverse kinematics.

    python -m robot_learning.motion.asset fetch      # sparse clone at the pinned commit
    python -m robot_learning.motion.asset verify     # hashes of the fetched files
    python -m robot_learning.motion.asset build      # regenerate the kinematic variants
    python -m robot_learning.motion.asset sheet      # frames/units/limits sheet (md + json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie"
MENAGERIE_COMMIT = "79a68d43c43bf2a2b281495be4c0fe7759506db2"
ASSET_DIR = Path("third_party/mujoco_menagerie/unitree_g1")
DATA_DIR = Path(__file__).resolve().parent / "data"

# SHA-256 of the files read from the pinned commit.
PINNED_SHA256 = {
    "g1.xml": "106adfe8ad759da081d4eaef3a34fc28d6c4c99f3c7f4a385decbac402a51489",
    "g1_with_hands.xml": "a6d88c9efde50e9715c71e590ce1a8d3515a0099df7f36e62add8204dae758ad",
    "scene.xml": "eee015f65b1049bb1ff55eb971cda22c260b9da7fd57c0bd7f63d85141c9db17",
    "scene_with_hands.xml": "8c42984b0c53a71792758be8f4623c14283bb01473b48f2f5176b990617eee4c",
    "LICENSE": "98335465f43a20b5850e4651db6e74c4aa1e9fc8e8813d38f345178045c0da50",
    "README.md": "e0ca5e85f68ff9554631c3ea6ac624b469d6018a37e273daa1234e43e3ad4395",
    "CHANGELOG.md": "6988f6caccbc0152af5136a8a2aaf5bb5bd84fea3293661202162f2f8aa92408",
}

VARIANTS = {
    "g1": ("g1.xml", "g1_kinematic.xml"),
    "g1_hands": ("g1_with_hands.xml", "g1_with_hands_kinematic.xml"),
}

# Task frames added as sites. Positions are in the parent body's frame, in metres. The hand
# point is the centre of the rubber hand mesh on the 29-DoF model and the palm mesh centre on
# the model with hands; the head point is the centre of the head mesh.
TASK_SITES = {
    "g1": {
        "left_hand": ("left_wrist_yaw_link", (0.106130, -0.003685, 0.003100)),
        "right_hand": ("right_wrist_yaw_link", (0.106128, 0.003684, 0.003100)),
        "head": ("torso_link", (0.007651, 0.000025, 0.385132)),
    },
    "g1_hands": {
        "left_hand": ("left_wrist_yaw_link", (0.083823, 0.004056, 0.000020)),
        "right_hand": ("right_wrist_yaw_link", (0.083823, -0.004056, -0.000020)),
        "head": ("torso_link", (0.007651, 0.000025, 0.385132)),
    },
}
TASK_FRAMES = ("left_hand", "right_hand", "left_foot", "right_foot", "head")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(dest: Path = Path("third_party/mujoco_menagerie")) -> Path:
    """Sparse, blob-filtered clone of Menagerie at the pinned commit (only unitree_g1/)."""
    dest = Path(dest)
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "-q", "--filter=blob:none", "--no-checkout", MENAGERIE_URL, str(dest)],
            check=True,
        )
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "unitree_g1"], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", MENAGERIE_COMMIT], check=True)
    verify(dest / "unitree_g1")
    return dest / "unitree_g1"


def verify(asset_dir: Path = ASSET_DIR) -> dict[str, str]:
    """Raise if any pinned file is missing or differs; returns the observed hashes."""
    seen = {}
    for name, want in PINNED_SHA256.items():
        path = Path(asset_dir) / name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing; run `python -m robot_learning.motion.asset fetch`"
            )
        got = sha256(path)
        if got != want:
            raise ValueError(f"{name}: sha256 {got} does not match the pinned {want}")
        seen[name] = got
    return seen


def build_kinematic(src: Path, variant: str) -> str:
    """Mesh-free MJCF of ``src`` with the task sites added; returns the XML text."""
    spec = mujoco.MjSpec.from_file(str(src))
    for geom in list(spec.geoms):
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            spec.delete(geom)
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    for name, (body, pos) in TASK_SITES[variant].items():
        site = spec.body(body).add_site()
        site.name = name
        site.pos = list(pos)
    spec.modelname = f"{spec.modelname}_kinematic"
    spec.compile()
    header = (
        f"<!-- Derived from {MENAGERIE_URL} unitree_g1/{Path(src).name} at commit "
        f"{MENAGERIE_COMMIT} (BSD-3-Clause, see LICENSE.unitree_g1). Mesh geoms removed and "
        "task sites added by robot_learning.motion.asset; bodies, joints, inertials, actuators, "
        "sensors and keyframes are unchanged. -->\n"
    )
    return header + spec.to_xml()


@lru_cache(maxsize=4)
def load_model(variant: str = "g1", full: bool = False) -> mujoco.MjModel:
    """Compiled model; ``full`` loads the fetched asset with meshes, not the committed variant."""
    src_name, kin_name = VARIANTS[variant]
    path = ASSET_DIR / src_name if full else DATA_DIR / kin_name
    if not path.exists():
        raise FileNotFoundError(path)
    return mujoco.MjModel.from_xml_path(str(path))


@dataclass(frozen=True)
class JointInfo:
    index: int
    name: str
    body: str
    parent_body: str
    axis: tuple[float, float, float]
    lower: float
    upper: float
    qpos_adr: int
    dof_adr: int
    armature: float
    frictionloss: float
    actuator: str | None
    kp: float | None
    force_limit: float | None


def joint_table(model: mujoco.MjModel) -> list[JointInfo]:
    """Hinge joints in model order with their limits and actuator data."""
    act_by_joint = {}
    for a in range(model.nu):
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            act_by_joint[int(model.actuator_trnid[a, 0])] = a
    rows = []
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        body = int(model.jnt_bodyid[j])
        a = act_by_joint.get(j)
        dof = int(model.jnt_dofadr[j])
        rows.append(
            JointInfo(
                index=j,
                name=model.joint(j).name,
                body=model.body(body).name,
                parent_body=model.body(int(model.body_parentid[body])).name,
                axis=tuple(float(x) for x in model.jnt_axis[j]),
                lower=float(model.jnt_range[j, 0]),
                upper=float(model.jnt_range[j, 1]),
                qpos_adr=int(model.jnt_qposadr[j]),
                dof_adr=dof,
                armature=float(model.dof_armature[dof]),
                frictionloss=float(model.dof_frictionloss[dof]),
                actuator=model.actuator(a).name if a is not None else None,
                kp=float(model.actuator_gainprm[a, 0]) if a is not None else None,
                force_limit=float(model.actuator_forcerange[a, 1]) if a is not None else None,
            )
        )
    return rows


def model_sheet(variant: str = "g1", full: bool = False) -> dict:
    """Everything a controller author needs to know about frames, units, limits and timing."""
    m = load_model(variant, full=full)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    joints = joint_table(m)
    sensors = []
    for s in range(m.nsensor):
        sensors.append(
            {
                "name": m.sensor(s).name,
                "type": mujoco.mjtSensor(m.sensor_type[s]).name,
                "site": m.site(int(m.sensor_objid[s])).name
                if m.sensor_objtype[s] == mujoco.mjtObj.mjOBJ_SITE
                else "",
                "noise": float(m.sensor_noise[s]),
                "cutoff": float(m.sensor_cutoff[s]),
                "dim": int(m.sensor_dim[s]),
            }
        )
    sites = {}
    for s in range(m.nsite):
        sites[m.site(s).name] = {
            "body": m.body(int(m.site_bodyid[s])).name,
            "pos_in_body": [round(float(x), 6) for x in m.site_pos[s]],
            "world_at_stand": [round(float(x), 4) for x in d.site_xpos[s]],
        }
    bodies = []
    for b in range(1, m.nbody):
        bodies.append(
            {
                "name": m.body(b).name,
                "parent": m.body(int(m.body_parentid[b])).name,
                "pos_in_parent": [round(float(x), 6) for x in m.body_pos[b]],
                "quat_in_parent_wxyz": [round(float(x), 6) for x in m.body_quat[b]],
                "mass_kg": round(float(m.body_mass[b]), 4),
                "world_at_stand": [round(float(x), 4) for x in d.xpos[b]],
            }
        )
    key_qpos = m.key_qpos[0]
    key_violations = {
        j.name: round(float(max(j.lower - key_qpos[j.qpos_adr], key_qpos[j.qpos_adr] - j.upper)), 6)
        for j in joints
        if key_qpos[j.qpos_adr] < j.lower - 1e-9 or key_qpos[j.qpos_adr] > j.upper + 1e-9
    }
    return {
        "variant": variant,
        "source": f"{MENAGERIE_URL} unitree_g1 @ {MENAGERIE_COMMIT}",
        "mujoco": mujoco.__version__,
        "units": {
            "length": "metre",
            "angle": "radian (compiler angle=radian)",
            "mass": "kilogram",
            "force_torque": "newton / newton-metre",
            "time": "second",
        },
        "conventions": {
            "world_frame": "z up, x forward, y to the robot's left at the stand keyframe",
            "quaternion": "w, x, y, z (MuJoCo order)",
            "free_joint_qpos": "3 position + 4 quaternion (wxyz) of the pelvis in the world",
            "free_joint_qvel": "3 linear velocity in world + 3 angular velocity in pelvis frame",
            "hinge_axis": "unit axis in the child body frame; positive angle is right-handed",
        },
        "timestep_s": float(m.opt.timestep),
        "integrator": mujoco.mjtIntegrator(m.opt.integrator).name,
        "gravity": [float(x) for x in m.opt.gravity],
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "nbody": int(m.nbody) - 1,
        "total_mass_kg": round(float(m.body_subtreemass[1]), 4),
        "actuator_semantics": (
            "position servos: torque = kp * (ctrl - q) - kv * qdot, with kp = 500 and kv set by "
            "dampratio = 1 from the reflected inertia; ctrl is a target angle in radians clamped "
            "to "
            "the joint range (inheritrange = 1); torque is clipped to the actuator forcerange"
        ),
        "stand_keyframe": {
            "pelvis_height_m": round(float(key_qpos[2]), 4),
            "outside_joint_range_rad": key_violations,
            "joint_qpos_nonzero": {
                j.name: round(float(key_qpos[j.qpos_adr]), 4)
                for j in joints
                if abs(key_qpos[j.qpos_adr]) > 1e-9
            },
        },
        "joints": [j.__dict__ for j in joints],
        "actuators": [
            {
                "index": a,
                "name": m.actuator(a).name,
                "joint": m.joint(int(m.actuator_trnid[a, 0])).name,
                "kp": float(m.actuator_gainprm[a, 0]),
                "kv": round(float(-m.actuator_biasprm[a, 2]), 4),
                "ctrl_range": [float(x) for x in m.actuator_ctrlrange[a]],
                "force_range": [float(x) for x in m.actuator_forcerange[a]],
            }
            for a in range(m.nu)
        ],
        "sensors": sensors,
        "sites": sites,
        "bodies": bodies,
    }


def _fmt_range(lo: float, hi: float) -> str:
    return f"{lo:.4f} to {hi:.4f} rad ({np.degrees(lo):.1f} to {np.degrees(hi):.1f} deg)"


def sheet_markdown(sheet: dict) -> str:
    """Human-readable sheet. Each joint gets its own short paragraph so it can be cited."""
    lines = [
        f"# {sheet['variant']} model sheet",
        "",
        f"Source: {sheet['source']} (BSD-3-Clause). Generated by "
        "`python -m robot_learning.motion.asset sheet` from the compiled model; do not edit by "
        "hand.",
        "",
        "## Units and conventions",
        "",
    ]
    for k, v in sheet["units"].items():
        lines.append(f"- {k.replace('_', ' ')}: {v}")
    for k, v in sheet["conventions"].items():
        lines.append(f"- {k.replace('_', ' ')}: {v}")
    lines += [
        "",
        "## Timing and size",
        "",
        f"The physics timestep is {sheet['timestep_s']} s with the {sheet['integrator']} "
        f"integrator and gravity {sheet['gravity']} m/s^2. The model has nq = {sheet['nq']} "
        f"position coordinates, nv = {sheet['nv']} velocity coordinates, nu = {sheet['nu']} "
        f"actuators and {sheet['nbody']} bodies, with a total mass of {sheet['total_mass_kg']} kg.",
        "",
        "## Actuators",
        "",
        f"Actuator semantics: {sheet['actuator_semantics']}.",
        "",
        "## Stand keyframe",
        "",
        f"The stand keyframe puts the pelvis at {sheet['stand_keyframe']['pelvis_height_m']} m "
        "with an identity orientation and every hinge joint at "
        + (
            "0 rad."
            if not sheet["stand_keyframe"]["joint_qpos_nonzero"]
            else "0 rad except " + json.dumps(sheet["stand_keyframe"]["joint_qpos_nonzero"]) + "."
        ),
        "",
    ]
    viol = sheet["stand_keyframe"]["outside_joint_range_rad"]
    if viol:
        lines += [
            "The stand keyframe puts "
            + ", ".join(f"{k} {v} rad" for k, v in viol.items())
            + " outside the joint range (MuJoCo does not clamp keyframes; clamp before using it "
            "as an IK seed or a position target).",
            "",
        ]
    lines += [
        "## Joints",
        "",
        "Joint order below is the qpos order after the 7 free-joint values, and also the actuator "
        "order.",
        "",
    ]
    for j in sheet["joints"]:
        act = (
            f"It is driven by actuator {j['actuator']} with kp {j['kp']:.0f} and a torque limit of "
            f"{j['force_limit']:.1f} Nm."
            if j["actuator"]
            else "It has no actuator."
        )
        lines += [
            f"### {j['name']}",
            "",
            f"Joint {j['name']} (hinge, joint index {j['index']}, qpos index {j['qpos_adr']}, "
            f"dof index {j['dof_adr']}) rotates body {j['body']} relative to {j['parent_body']} "
            f"about axis {list(j['axis'])}. Its range is {_fmt_range(j['lower'], j['upper'])}. "
            f"Armature {j['armature']} kg m^2, friction loss {j['frictionloss']} Nm. {act}",
            "",
        ]
    lines += ["## Sensors", ""]
    for s in sheet["sensors"]:
        lines.append(
            f"- {s['name']}: {s['type']} at site {s['site']}, {s['dim']} values, noise "
            f"{s['noise']}, cutoff {s['cutoff']}"
        )
    lines += ["", "## Sites", ""]
    for name, s in sheet["sites"].items():
        lines.append(
            f"- {name}: on body {s['body']} at {s['pos_in_body']} (m, body frame); "
            f"{s['world_at_stand']} in the world at the stand keyframe"
        )
    lines += ["", "## Bodies", ""]
    for b in sheet["bodies"]:
        lines.append(
            f"- {b['name']}: child of {b['parent']} at {b['pos_in_parent']} m, quaternion "
            f"{b['quat_in_parent_wxyz']}, mass {b['mass_kg']} kg, "
            f"world {b['world_at_stand']} at stand"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.motion.asset")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    sub.add_parser("verify")
    sub.add_parser("build")
    sh = sub.add_parser("sheet")
    sh.add_argument("--out", default="projects/02_motionbridge")
    sh.add_argument("--json", default="reports/step5")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        print(fetch())
    elif args.cmd == "verify":
        for k, v in verify().items():
            print(f"{k} {v}")
    elif args.cmd == "build":
        verify()
        for variant, (src, dst) in VARIANTS.items():
            (DATA_DIR / dst).write_text(build_kinematic(ASSET_DIR / src, variant))
            print("wrote", DATA_DIR / dst)
    elif args.cmd == "sheet":
        for variant in VARIANTS:
            sheet = model_sheet(variant)
            Path(args.json).mkdir(parents=True, exist_ok=True)
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.json) / f"{variant}_model_sheet.json").write_text(
                json.dumps(sheet, indent=1)
            )
            name = "G1_MODEL.md" if variant == "g1" else "G1_HANDS_MODEL.md"
            (Path(args.out) / name).write_text(sheet_markdown(sheet))
            print("wrote", Path(args.out) / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
