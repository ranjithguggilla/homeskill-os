"""Step six: episode schema, BVH reading, validation, cleaning, resampling and augmentation."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from robot_learning.motion import augment as A
from robot_learning.motion import clean as C
from robot_learning.motion import corrupt, human, synthetic
from robot_learning.motion import quat as Q
from robot_learning.motion import schema as S
from robot_learning.motion.resample import resample
from robot_learning.motion.validate import validate

logging.getLogger("fastmcp").setLevel(logging.CRITICAL)

BVH = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
  JOINT LeftUpLeg
  {
    OFFSET 1 0 0
    CHANNELS 3 Zrotation Yrotation Xrotation
    End Site
    {
      OFFSET 0 -2 0
    }
  }
  JOINT Spine
  {
    OFFSET 0 1 0
    CHANNELS 3 Zrotation Yrotation Xrotation
    End Site
    {
      OFFSET 0 1 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.5
0 10 0 0 0 0 0 0 0 0 0 0
1 10 0 90 0 0 0 0 90 0 0 0
"""


@pytest.fixture
def clip():
    return synthetic.make_episode("walk", synthetic.PERFORMERS[1], duration_s=3.0, fps=60.0)


def test_schema_round_trip_and_hash(tmp_path, clip):
    p = S.save(clip, tmp_path / "a.h5")
    back = S.load(p)
    assert back.metadata() == clip.metadata()
    assert np.array_equal(back.joint_quat, clip.joint_quat)
    assert back.content_hash() == clip.content_hash()


def test_schema_rejects_bad_shapes_and_metadata(clip):
    bad = clip.copy()
    bad.root_pos = bad.root_pos[:-1]
    with pytest.raises(S.SchemaError, match="root_pos"):
        S.check(bad)
    with pytest.raises(S.SchemaError, match="metadata"):
        S.check(clip.copy(split="holdout"))
    with pytest.raises(S.SchemaError, match="parents"):
        S.check(clip.copy(parents=[-1, 3, *clip.parents[2:]]))


def test_schema_detects_tampering(tmp_path, clip):
    import h5py

    p = S.save(clip, tmp_path / "a.h5")
    with h5py.File(p, "r+") as f:
        f["root_pos"][0, 0] += 1.0
    with pytest.raises(S.SchemaError, match="hash"):
        S.load(p)


def test_schema_migrates_0_9(tmp_path, clip):
    import h5py

    meta = clip.metadata()
    meta["schema_version"] = "0.9.0"
    del meta["consent"]
    quat = clip.joint_quat.copy()
    quat[:, 0] = clip.root_quat
    p = tmp_path / "old.h5"
    with h5py.File(p, "w") as f:
        f.attrs["metadata"] = json.dumps(meta)
        for k in ("time", "offsets", "root_pos", "valid"):
            f[k] = getattr(clip, k)
        f["quat"] = quat
    ep = S.load(p)
    assert ep.schema_version == S.SCHEMA_VERSION
    assert np.allclose(ep.root_quat, clip.root_quat)
    assert "not recorded" in ep.consent


def test_bvh_reader_and_forward_kinematics(tmp_path):
    p = tmp_path / "t.bvh"
    p.write_text(BVH)
    ep = human.bvh_to_episode(
        p,
        episode_id="t",
        subject_id="s",
        session_id="s",
        source="test",
        licence="MIT",
        consent="n/a",
        length_unit="m",
    )
    assert ep.joint_names == ["Hips", "LeftUpLeg", "Spine"]
    assert ep.parents == [-1, 0, 0]
    assert ep.frame_rate_hz == 2.0
    gpos, _ = human.forward(ep)
    assert np.allclose(gpos[0, 1], [1, 10, 0])
    # frame 1: root turned 90 deg about Z, so the LeftUpLeg offset (1, 0, 0) points along +Y
    assert np.allclose(gpos[1, 1], [1, 11, 0], atol=1e-9)
    # Spine turned 90 deg about Y does not move the spine joint itself
    assert np.allclose(gpos[1, 2], [0, 10, 0], atol=1e-9)


def test_bvh_matches_independent_reader(tmp_path):
    bvhio = pytest.importorskip("bvhio")
    p = tmp_path / "t.bvh"
    p.write_text(BVH)
    ep = human.bvh_to_episode(
        p,
        episode_id="t",
        subject_id="s",
        session_id="s",
        source="t",
        licence="t",
        consent="t",
        length_unit="m",
    )
    gpos, _ = human.forward(ep)
    root = bvhio.readAsHierarchy(str(p))
    for f in range(2):
        root.loadPose(f)
        for j in root.layout():
            k = ep.joint_names.index(j[0].Name)
            assert np.allclose(np.array(j[0].PositionWorld), gpos[f, k], atol=1e-5)


def test_robot_frame_conversion_keeps_shape(tmp_path):
    p = tmp_path / "t.bvh"
    p.write_text(BVH)
    ep = human.bvh_to_episode(
        p,
        episode_id="t",
        subject_id="s",
        session_id="s",
        source="t",
        licence="t",
        consent="t",
        length_unit="cm",
    )
    out = human.to_robot_frame(ep, 0.01)
    g0, _ = human.forward(ep)
    g1, _ = human.forward(out)
    # Y-up (x, y, z) -> Z-up (z, x, y), scaled
    assert np.allclose(g1, g0[..., [2, 0, 1]] * 0.01, atol=1e-12)
    assert out.coordinate_system["length_unit"] == "m"


def test_validator_passes_clean_scripted_clips():
    for p in synthetic.PERFORMERS[:3]:
        for m in synthetic.MOTIONS:
            rep = validate(synthetic.make_episode(m, p, duration_s=2.0, fps=30.0))
            assert rep.ok, (m, rep.checks_failed)


@pytest.mark.parametrize(
    ("kind", "check"),
    [
        ("short_gaps", "missing"),
        ("spikes", "outliers"),
        ("quat_scale", "quat_norm"),
        ("wrong_unit", "units"),
        ("unit_unlabelled", "units"),
        ("time_shuffle", "timestamps"),
        ("duplicate_frames", "timestamps"),
        ("wrong_rate", "timestamps"),
        ("lr_swap", "joint_mapping"),
        ("renamed_joint", "joint_mapping"),
        ("splice", "continuity"),
    ],
)
def test_each_corruption_is_detected(clip, kind, check):
    ep, _ = corrupt.apply(kind, clip, np.random.default_rng(3))
    assert check in validate(ep).checks_failed


def test_sign_flips_are_not_errors(clip):
    ep, _ = corrupt.apply("sign_flips", clip, np.random.default_rng(1))
    rep = validate(ep)
    assert rep.ok
    assert any("sign flips" in f.message for f in rep.findings)


def test_scripted_cleaner_repairs_gaps_and_spikes(clip):
    rng = np.random.default_rng(5)
    ep, _ = corrupt.apply("short_gaps", clip, rng)
    ep, _ = corrupt.apply("spikes", ep, rng)
    res = C.scripted_clean(ep)
    assert res.decision == "accept"
    from robot_learning.motion.clean_bench import compare, reference

    assert compare(res.episode, reference(clip))["mpjpe_m"] < 0.02


def test_cleaners_on_planted_variants():
    from robot_learning.agents.motion_team import run_arm
    from robot_learning.motion.clean_bench import score

    clips = [
        synthetic.make_episode(m, p, duration_s=3.0, fps=60.0)
        for p in synthetic.PERFORMERS[:3]
        for m in ("walk", "reach")
    ]
    variants = corrupt.make_variants(clips, 14, seed=42)
    scores = {
        a: score(variants, run_arm(a, [v.episode for v in variants]), a)
        for a in ("scripted", "team")
    }
    assert scores["team"]["correct"] >= scores["scripted"]["correct"]
    assert scores["team"]["outcomes"]["bad_accept"] == 0
    assert scores["team"]["tool_calls_mean"] > 0


def test_longest_intact_accounts_for_cuts(clip):
    d = [{"kind": "splice", "frame": 30}]
    assert corrupt.longest_intact_s(clip, d) == pytest.approx(clip.time[-1] - clip.time[30])


def test_swap_left_right_round_trip(clip):
    once = C.swap_left_right(clip, ["arm"])
    assert "right_wrist" in once.joint_names and once.joint_names != clip.joint_names
    assert "joint_mapping" in validate(once).checks_failed
    assert C.swap_left_right(once, ["arm"]).joint_names == clip.joint_names


def test_fuzzy_names_recovers_a_typo(clip):
    ep = clip.copy(joint_names=["left_wrst" if n == "left_wrist" else n for n in clip.joint_names])
    assert "joint_mapping" in validate(ep).checks_failed
    fixed = C.remap_names(ep, C.fuzzy_name_mapping(ep))
    assert validate(fixed).ok


def test_slerp_resampling_matches_closed_form():
    p = synthetic.PERFORMERS[0]
    src = synthetic.make_episode("wave", p, duration_s=2.0, fps=120.0, phase=0.3)
    src.joint_quat[::7] *= -1  # sign flips, as recorded data has
    out = resample(src, 47.0)
    _, _, jq = synthetic.pose_at("wave", out.time, p, 0.3)
    assert np.degrees(Q.angle_between(out.joint_quat, jq).max()) < 0.05
    # componentwise lerp across a q -> -q flip lands near zero and swings off
    naive = resample(src, 47.0, rot="nlerp_naive")
    assert np.degrees(Q.angle_between(naive.joint_quat, jq).max()) > 10


def test_mirror_and_split_before_augment():
    eps = [
        synthetic.make_episode("walk", p, duration_s=1.0, fps=30.0, session_id="a")
        for p in synthetic.PERFORMERS[:4]
    ]
    split = {"syn01": "train", "syn02": "train", "syn03": "dev", "syn04": "test"}
    with pytest.raises(ValueError, match="assign splits"):
        A.augment(eps)
    eps = A.assign_splits(eps, split)
    aug = A.augment(eps)
    counts = A.check_no_leakage(eps + aug)
    assert counts["train"] == {"clips": 2, "augmented": 6, "performers": 2}
    m = A.mirror(eps[0])
    k0, k1 = human.keypoints(eps[0]), human.keypoints(m)
    assert np.allclose(k1["right_wrist"] * [1, -1, 1], k0["left_wrist"])
    leak = aug[0].copy(split="test")
    with pytest.raises(AssertionError, match="leakage"):
        A.check_no_leakage(eps + [leak])


def test_workbench_guardrails():
    import asyncio

    from fastmcp import Client

    from robot_learning.agents.motion_server import Workbench, build_server

    bench = Workbench()
    ep = synthetic.make_episode("stand", synthetic.PERFORMERS[0], duration_s=1.0, fps=30.0)
    bench.add(ep)
    server = build_server(bench)

    async def go():
        async with Client(server) as c:
            r = await c.call_tool(
                "apply", {"clip_id": ep.episode_id, "operation": "rm_rf"}, raise_on_error=False
            )
            assert r.is_error
            r = await c.call_tool(
                "apply",
                {"clip_id": ep.episode_id, "operation": "fill_gaps", "params": {"max_gap_s": 5}},
                raise_on_error=False,
            )
            assert r.is_error
            r = await c.call_tool(
                "finalize",
                {"clip_id": ep.episode_id, "decision": "accept", "reason": "x"},
                raise_on_error=False,
            )
            assert r.is_error  # under the 2 s minimum
            r = await c.call_tool("remember", {"clip_id": ep.episode_id}, raise_on_error=False)
            assert r.is_error  # only accepted clips are remembered

    asyncio.run(go())


def test_amass_reader_is_gated_and_rotates_to_x_forward(tmp_path, monkeypatch):
    from robot_learning.motion import amass

    rng = np.random.default_rng(0)
    template = np.zeros((22, 3))
    for k, p in enumerate(amass.SMPL_PARENTS):
        if p >= 0:
            template[k] = template[p] + rng.normal(scale=0.1, size=3)
    n = 5
    poses = rng.normal(scale=0.3, size=(n, 66))
    trans = rng.normal(size=(n, 3))
    npz = tmp_path / "clip.npz"
    np.savez(npz, poses=poses, trans=trans, mocap_framerate=60.0)
    monkeypatch.delenv("HOMESKILL_AMASS_LICENCE", raising=False)
    with pytest.raises(amass.AmassGateError):
        amass.read(npz, template, subject_id="a", session_id="a")
    monkeypatch.setenv("HOMESKILL_AMASS_LICENCE", "accepted")
    with pytest.raises(amass.AmassGateError, match="runs"):
        amass.read(npz, template, subject_id="a", session_id="a", out_dir=tmp_path)
    ep = amass.read(npz, template, subject_id="a", session_id="a")
    S.check(ep)
    # reference: plain SMPL forward kinematics in the original frame, then rotated
    rot = Q.exp(poses.reshape(n, 22, 3))
    g = np.zeros((n, 22, 3))
    gr = np.zeros((n, 22, 4))
    for k, p in enumerate(amass.SMPL_PARENTS):
        if p < 0:
            gr[:, k] = rot[:, k]
            g[:, k] = trans + template[0]
        else:
            gr[:, k] = Q.mul(gr[:, p], rot[:, k])
            g[:, k] = g[:, p] + Q.rotate(
                gr[:, p], np.broadcast_to(template[k] - template[p], (n, 3))
            )
    mine, _ = human.forward(ep)
    assert np.allclose(mine[:, :22], g @ amass.TO_X_FORWARD.T, atol=1e-9)
