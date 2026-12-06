"""MotionBridge step six: motion data engineering and retargeting, end to end.

    python -m robot_learning.motion.prepare fetch            # 41 CMU clips, hash-checked
    python -m robot_learning.motion.prepare ingest           # validate, clean, resample, store
    python -m robot_learning.motion.prepare resample-study   # slerp vs shortcuts, exact truth
    python -m robot_learning.motion.prepare clean-bench --split dev   # build the arms here
    python -m robot_learning.motion.prepare clean-bench --split test  # once, arms frozen
    python -m robot_learning.motion.prepare retarget --split test     # naive vs IK, ablations
    python -m robot_learning.motion.prepare augment          # split first, then augment
    python -m robot_learning.motion.prepare overlay --clip 69_70
    python -m robot_learning.motion.prepare synthetic        # scripted clips through it all (S0)

Raw clips are never committed; cleaned episodes go to ``runs/step6/episodes`` (gitignored) and
every number lands in ``reports/step6/*.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np

from . import clean as C
from . import clean_bench as B
from . import cmu, corrupt, feasibility, retarget, synthetic
from . import quat as Q
from .augment import assign_splits, augment, check_no_leakage
from .human import keypoints
from .resample import resample
from .schema import save
from .validate import validate, write_reports

OUT = Path("reports/step6")
EPISODES = Path("runs/step6/episodes")
RETARGET_HZ = 30.0
BENCH = {"dev": (7_000_000, 120), "test": (7_100_000, 240)}
ARMS = ("scripted", "scripted_plus", "team_no_memory", "team")


def _json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_np) + "\n")


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _quiet():
    import logging

    logging.getLogger("fastmcp").setLevel(logging.CRITICAL)
    logging.getLogger("mcp").setLevel(logging.CRITICAL)
    warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------------------------


def ingest(out: Path = OUT) -> dict:
    """Raw validation, team cleaning, 30 Hz resampling and storage of every CMU clip."""
    from robot_learning.agents.motion_team import run_team

    _quiet()
    cmu.verify()
    raw = [cmu.load_clip(c) for c in cmu.CLIPS]
    reports = [validate(e) for e in raw]
    t0 = time.perf_counter()
    res = run_team(
        raw,
        memory_path=out / "performer_memory_ingest.json",
        log_path=out / "ingest_tool_calls.jsonl",
    )
    decisions = {r.clip_id: {"decision": r.decision, "reason": r.reason} for r in res}
    frame_report = write_reports(reports, decisions, out / "ingest")
    EPISODES.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep, r, rep in zip(raw, res, reports, strict=True):
        row = {
            "clip": ep.episode_id,
            "subject": ep.subject_id,
            "split": ep.split,
            "description": ep.description,
            "raw_frames": ep.n_frames,
            "raw_rate_hz": round(ep.frame_rate_hz, 3),
            "raw_checks_failed": rep.checks_failed,
            "raw_info": [f.message for f in rep.findings if f.severity == "info"],
            "decision": r.decision,
            "reason": r.reason,
            "tool_calls": r.tool_calls,
        }
        if r.episode is not None:
            e30 = resample(r.episode, RETARGET_HZ)
            save(e30, EPISODES / f"{ep.episode_id}.h5")
            row |= {
                "frames_30hz": e30.n_frames,
                "duration_s": round(C.duration_s(e30), 3),
                "ops": [x["op"] for x in e30.cleaning_log],
            }
        rows.append(row)
    summary = {
        "clips": len(raw),
        "accepted": sum(r.decision == "accept" for r in res),
        "seconds": round(time.perf_counter() - t0, 2),
        "raw_findings_failed": sum(bool(r.checks_failed) for r in reports),
        "sign_flip_clips": sum(any("sign flips" in f.message for f in r.findings) for r in reports),
        "frame_report": frame_report,
        "by_split": {
            s: {
                "clips": sum(r["split"] == s for r in rows),
                "performers": len({r["subject"] for r in rows if r["split"] == s}),
                "seconds_30hz": round(
                    sum(r.get("duration_s", 0) for r in rows if r["split"] == s), 1
                ),
            }
            for s in ("train", "dev", "test")
        },
        "rows": rows,
    }
    _json(out / "ingest.json", summary)
    return summary


# ---------------------------------------------------------------------------------------------


def _rot_err(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return Q.angle_between(a, b)


def resample_study(out: Path = OUT) -> dict:
    """Synthetic clips against exact truth, and CMU clips by hold-out (decimate, rebuild)."""
    methods = [
        ("slerp", "linear"),
        ("slerp", "cubic"),
        ("nlerp_naive", "linear"),
        ("euler", "linear"),
    ]
    res: dict = {"synthetic": {}, "cmu_holdout": {}}
    # synthetic: 120 Hz source with random sign flips (as recorded data has), new grids
    rng = np.random.default_rng(11)
    for tgt in (30.0, 50.0, 200.0):
        acc = {f"{r}+{p}": {"rot": [], "pos": [], "kp": []} for r, p in methods}
        for p in synthetic.PERFORMERS[:4]:
            for motion in synthetic.MOTIONS:
                src = synthetic.make_episode(
                    motion, p, duration_s=4.0, fps=120.0, phase=float(rng.uniform(0, 6))
                )
                flips = rng.random(src.joint_quat.shape[:2]) < 0.1
                src.joint_quat[flips] *= -1
                for r, pm in methods:
                    o = resample(src, tgt, rot=r, pos=pm)
                    root, rq, jq = synthetic.pose_at(
                        motion, o.time, p, float(src.description.split()[-1])
                    )
                    truth = o.copy(root_pos=root, root_quat=rq, joint_quat=jq)
                    k = f"{r}+{pm}"
                    acc[k]["rot"].append(float(np.max(_rot_err(o.joint_quat, jq))))
                    acc[k]["pos"].append(float(np.max(np.linalg.norm(o.root_pos - root, axis=1))))
                    ko, kt = keypoints(o), keypoints(truth)
                    acc[k]["kp"].append(
                        float(np.max([np.linalg.norm(ko[n] - kt[n], axis=1).max() for n in kt]))
                    )
        res["synthetic"][f"{tgt:g}hz"] = {
            k: {
                "clips": len(v["rot"]),
                "max_rot_err_deg": float(np.degrees(max(v["rot"]))),
                "median_max_rot_err_deg": float(np.degrees(np.median(v["rot"]))),
                "max_root_err_mm": 1000 * max(v["pos"]),
                "max_keypoint_err_mm": 1000 * max(v["kp"]),
                "median_max_keypoint_err_mm": 1000 * float(np.median(v["kp"])),
            }
            for k, v in acc.items()
        }
    # CMU hold-out: keep every 4th frame (30 Hz), rebuild 120 Hz, score the dropped frames
    acc = {f"{r}+{p}": {"kp": [], "rot": []} for r, p in methods}
    pre: dict[str, list] = {"none": []}
    for clip in [c for c in cmu.CLIPS if cmu.SPLIT[c[:2]] != "test"]:
        ep = C.to_metres(C.normalise_quats(cmu.load_clip(clip)))
        keep = np.arange(0, ep.n_frames, 4)
        drop = np.setdiff1d(np.arange(keep[-1] + 1), keep)
        low = C.take(ep, keep)
        low.frame_rate_hz = ep.frame_rate_hz / 4
        truth = C.take(ep, drop)
        kt = keypoints(truth)
        for r, pm in methods:
            o = resample(low, ep.frame_rate_hz, rot=r, pos=pm, times=ep.time[drop])
            ko = keypoints(o)
            err = np.stack([np.linalg.norm(ko[n] - kt[n], axis=1) for n in kt], axis=1)
            acc[f"{r}+{pm}"]["kp"].append(err)
            acc[f"{r}+{pm}"]["rot"].append(_rot_err(o.joint_quat, truth.joint_quat).ravel())
        # aliasing: how much does a 12 Hz zero-phase low-pass before 120 -> 30 Hz decimation
        # change the result? Small numbers mean the capture has little content above 12 Hz.
        a = keypoints(resample(ep, 30.0, prefilter="none"))
        b = keypoints(resample(ep, 30.0, prefilter="butter"))
        pre["none"].append(np.stack([np.linalg.norm(a[n] - b[n], axis=1) for n in a], axis=1))
    res["cmu_holdout"] = {
        k: {
            "clips": len(v["kp"]),
            "frames": int(sum(len(x) for x in v["kp"])),
            "mpjpe_mm": 1000 * float(np.mean(np.concatenate(v["kp"]))),
            "p99_mm": 1000 * float(np.percentile(np.concatenate(v["kp"]), 99)),
            "max_mm": 1000 * float(np.max(np.concatenate(v["kp"]))),
            "rot_p99_deg": float(np.degrees(np.percentile(np.concatenate(v["rot"]), 99))),
            "rot_max_deg": float(np.degrees(np.max(np.concatenate(v["rot"])))),
        }
        for k, v in acc.items()
    }
    allpre = np.concatenate([x.ravel() for x in pre["none"]])
    res["prefilter_change_mm"] = {
        "mean": 1000 * float(allpre.mean()),
        "p99": 1000 * float(np.percentile(allpre, 99)),
        "max": 1000 * float(allpre.max()),
    }
    _json(out / "resample.json", res)
    return res


# ---------------------------------------------------------------------------------------------


def clean_bench(split: str, out: Path = OUT, n: int | None = None, arms=ARMS) -> dict:
    from robot_learning.agents.motion_team import run_arm

    _quiet()
    seed, default_n = BENCH[split]
    clips = cmu.load_split(split)
    variants = corrupt.make_variants(clips, n or default_n, seed)
    result = {
        "split": split,
        "seed": seed,
        "variants": len(variants),
        "clips": len(clips),
        "arms": {},
    }
    correct = {}
    rows = []
    for arm in arms:
        kw = {}
        if arm == "team":
            mem = out / f"performer_memory_{split}.json"
            if mem.exists():
                mem.unlink()
            kw = {"memory_path": mem, "log_path": out / f"clean_bench_{split}_team_calls.jsonl"}
        res = run_arm(arm, [v.episode for v in variants], **kw)
        s = B.score(variants, res, arm)
        rows.extend(s.pop("rows"))
        result["arms"][arm] = s
        correct[arm] = [
            r["outcome"] in ("good_accept", "correct_reject") for r in rows if r["arm"] == arm
        ]
    result["expected"] = {
        "accept": sum(v.expected == "accept" for v in variants),
        "reject": sum(v.expected == "reject" for v in variants),
        "clean_controls": sum(not v.kinds for v in variants),
    }
    # rejected-frame and rejected-clip reports for the variants as the validator first saw them,
    # with the team's final decisions
    team_rows = {
        r["clip"]: {"decision": r["decision"], "reason": r["reason"], "kinds": r["kinds"]}
        for r in rows
        if r["arm"] == arms[-1]
    }
    result["reports"] = write_reports(
        [validate(v.episode) for v in variants], team_rows, out / f"bench_{split}"
    )
    if "team" in correct:
        result["paired"] = {
            f"team_vs_{a}": B.paired_bootstrap(correct["team"], correct[a])
            for a in arms
            if a != "team"
        }
    with open(out / f"clean_bench_{split}_rows.csv", "w", newline="") as fh:
        keys = [
            "arm",
            "clip",
            "kinds",
            "expected",
            "decision",
            "outcome",
            "reason",
            "tool_calls",
            "seconds",
            "detected",
            "mpjpe_m",
            "kept",
        ]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    _json(out / f"clean_bench_{split}.json", result)
    return result


# ---------------------------------------------------------------------------------------------


def _load_split_episodes(split: str):
    from .schema import load

    eps = []
    for c in cmu.CLIPS:
        p = EPISODES / f"cmu-{c}.h5"
        if cmu.SPLIT[c[:2]] == split and p.exists():
            eps.append(load(p))
    return eps


def _summarise(rows: list[dict], key: str) -> dict:
    ok = [r for r in rows if r[key]["geometric"]["retargetable"]]
    wrist = np.concatenate([r[key]["_wrist"] for r in ok]) if ok else np.array([np.nan])
    drift = np.concatenate([r[key]["_drift"] for r in rows])
    return {
        "clips": len(rows),
        "retargetable": len(ok),
        "rejection_rate": 1 - len(ok) / len(rows),
        "rejected_frame_fraction": sum(r[key]["geometric"]["rejected_frames"] for r in rows)
        / sum(r["frames"] for r in rows),
        "wrist_median_m": float(np.median(wrist)),
        "wrist_p95_m": float(np.percentile(wrist, 95)),
        "foot_drift_median_m": float(np.median(drift)) if len(drift) else None,
        "foot_drift_p95_m": float(np.percentile(drift, 95)) if len(drift) else None,
        "stance_phases": int(len(drift)),
        "penetration_frames": int(sum(r[key]["geometric"]["penetration_frames"] for r in rows)),
        "penetration_max_m": float(max(r[key]["geometric"]["penetration_max_m"] for r in rows)),
        "limit_violation_max_rad": float(
            max(r[key]["geometric"]["limit_violation_rad"] for r in rows)
        ),
        "feasible_fraction": float(
            sum(r[key]["dynamic"]["feasible_fraction"] * r["frames"] for r in rows)
            / sum(r["frames"] for r in rows)
        ),
        "torque_ok_fraction": float(
            sum(r[key]["dynamic"]["torque_ok_fraction"] * r["frames"] for r in rows)
            / sum(r["frames"] for r in rows)
        ),
        "support_ok_fraction": float(
            sum(r[key]["dynamic"]["support_ok_fraction"] * r["frames"] for r in rows)
            / sum(r["frames"] for r in rows)
        ),
        "seconds_per_frame": float(
            sum(r[key]["seconds"] for r in rows) / sum(r["frames"] for r in rows)
        ),
    }


METHODS = {
    "naive": {},
    "ik": {},  # shipped setting, chosen on dev by ``tune``: collision weight 5, no smoothing
    "ik_smoothed": {"smooth": True},
    "ik_no_stance_lock": {"stance_lock": False},
    "ik_no_collision": {"collisions": False},
}


TUNE_GRID = {
    f"w{w:g}_{'s6' if sm else 'raw'}": {"weights": {"collision": float(w)}, "smooth": sm}
    for w in (5, 20, 50)
    for sm in (True, False)
}


def choose(summary: dict) -> str:
    """Decision rule for the IK settings, written before the dev runs it judges.

    1. most retargetable clips; 2. then the lowest rejected-frame fraction; 3. then the lowest
    median planted-foot drift; 4. then the highest dynamically feasible fraction.
    """
    return min(
        (k for k in summary if k != "human_source"),
        key=lambda k: (
            -summary[k]["retargetable"],
            round(summary[k]["rejected_frame_fraction"], 4),
            round(summary[k]["foot_drift_median_m"], 4),
            -summary[k]["feasible_fraction"],
        ),
    )


def tune(out: Path = OUT, reuse: bool = False) -> dict:
    """Collision weight x smoothing on the dev performers only; the rule above picks."""
    cached = out / "tune" / "retarget_dev.json"
    if reuse and cached.exists():
        r = json.loads(cached.read_text())
    else:
        saved = dict(METHODS)
        METHODS.clear()
        METHODS.update(TUNE_GRID)
        try:
            r = retarget_split("dev", out / "tune", tuple(TUNE_GRID))
        finally:
            METHODS.clear()
            METHODS.update(saved)
    pick = choose(r["summary"])
    res = {"grid": TUNE_GRID, "summary": r["summary"], "chosen": pick, "rule": choose.__doc__}
    _json(out / "tune.json", res)
    return res


HAND_MARGINS = (0.01, 0.02, 0.03, 0.05)


def hand_margin_study(out: Path = Path("reports/step8")) -> dict:
    """Step eight, carried from step six: the hand-capsule clearance, decided on train + dev.

    Rule (written before the runs): the same ``choose`` ordering as the step-six tuning (most
    retargetable clips, then fewest rejected frames, then lowest foot drift, then most feasible
    frames) over train and dev clips pooled; ties go to the shipped 0.01 m. The chosen margin
    then runs once on test; that is a second test run and is reported as one.
    """
    saved = dict(METHODS)
    grid = {f"hand{m * 100:g}cm": {"hand_margin": m} for m in HAND_MARGINS}
    METHODS.clear()
    METHODS.update(grid)
    try:
        res = {s: retarget_split(s, out / "hand_margin", tuple(grid)) for s in ("train", "dev")}
        pooled = {}
        for k in grid:
            rows = [res[s]["summary"][k] for s in ("train", "dev")]
            n = sum(r["clips"] for r in rows)
            pooled[k] = {
                "clips": n,
                "retargetable": sum(r["retargetable"] for r in rows),
                "rejected_frame_fraction": float(
                    np.mean([r["rejected_frame_fraction"] for r in rows])
                ),
                "foot_drift_median_m": float(np.mean([r["foot_drift_median_m"] for r in rows])),
                "feasible_fraction": float(np.mean([r["feasible_fraction"] for r in rows])),
                "wrist_median_m": float(np.mean([r["wrist_median_m"] for r in rows])),
            }
        pick = choose(pooled)
        test = retarget_split("test", out / "hand_margin_test", ("hand1cm", pick))
    finally:
        METHODS.clear()
        METHODS.update(saved)
    result = {
        "grid": {k: v["hand_margin"] for k, v in grid.items()},
        "decision_set": pooled,
        "chosen": pick,
        "rule": hand_margin_study.__doc__,
        "test": {k: test["summary"][k] for k in test["summary"] if k != "human_source"},
        "test_clips": [
            {
                "clip": r["clip"],
                **{k: r[k]["geometric"]["retargetable"] for k in ("hand1cm", pick)},
            }
            for r in test["clips"]
        ],
    }
    _json(out / "hand_margin.json", result)
    return result


def retarget_split(split: str, out: Path = OUT, methods=tuple(METHODS)) -> dict:
    robot = retarget.make_robot()
    eps = _load_split_episodes(split)
    if not eps:
        raise SystemExit("no cleaned episodes: run `prepare ingest` first")
    rows = []
    store = Path("runs/step6/retarget")
    store.mkdir(parents=True, exist_ok=True)
    for ep in eps:
        tg = retarget.make_targets(ep, robot)
        row = {
            "clip": ep.episode_id,
            "subject": ep.subject_id,
            "frames": ep.n_frames,
            "scales": tg.scales,
        }
        for name in methods:
            t0 = time.perf_counter()
            if name == "naive":
                q = retarget.naive_map(ep, robot, tg)
            else:
                q = retarget.ik_retarget(ep, robot, tg, **METHODS[name]).q
            secs = time.perf_counter() - t0
            g = feasibility.geometric(robot, q, tg)
            d = feasibility.dynamic(robot, q, RETARGET_HZ)
            np.save(store / f"{ep.episode_id}.{name}.npy", q)
            row[name] = {
                "seconds": secs,
                "_wrist": g.pop("wrist_err_m"),
                "_drift": g.pop("foot_drift_m"),
                "_human_drift": g.pop("human_drift_m"),
                "geometric": g,
                "dynamic": d,
            }
        rows.append(row)
    summary = {m: _summarise(rows, m) for m in methods}
    human = np.concatenate([r[methods[0]]["_human_drift"] for r in rows])
    summary["human_source"] = {
        "foot_drift_median_m": float(np.median(human)),
        "stance_phases": int(len(human)),
    }
    # paired per-clip comparison of foot drift, naive vs IK (clip means), bootstrap over clips
    paired = {}
    if "naive" in methods and "ik" in methods:
        a = np.array(
            [np.mean(r["ik"]["_drift"]) if len(r["ik"]["_drift"]) else np.nan for r in rows]
        )
        b = np.array(
            [np.mean(r["naive"]["_drift"]) if len(r["naive"]["_drift"]) else np.nan for r in rows]
        )
        keep = np.isfinite(a) & np.isfinite(b)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, keep.sum(), size=(10_000, keep.sum()))
        diff = (a[keep][idx] - b[keep][idx]).mean(axis=1)
        paired["drift_ik_minus_naive_m"] = {
            "clips": int(keep.sum()),
            "mean": float((a[keep] - b[keep]).mean()),
            "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "ik_lower_in_clips": int((a[keep] < b[keep]).sum()),
        }
    clean_rows = []
    for r in rows:
        c = {k: v for k, v in r.items() if k not in methods}
        for m in methods:
            c[m] = {
                "seconds": r[m]["seconds"],
                "geometric": r[m]["geometric"],
                "dynamic": r[m]["dynamic"],
                "wrist_median_m": float(np.median(r[m]["_wrist"])),
                "wrist_p95_m": float(np.percentile(r[m]["_wrist"], 95)),
                "foot_drift_mean_m": float(np.mean(r[m]["_drift"]))
                if len(r[m]["_drift"])
                else None,
            }
        clean_rows.append(c)
    result = {"split": split, "summary": summary, "paired": paired, "clips": clean_rows}
    _json(out / f"retarget_{split}.json", result)
    return result


# ---------------------------------------------------------------------------------------------


def augment_report(out: Path = OUT) -> dict:
    from .schema import load

    eps = [load(p) for p in sorted(EPISODES.glob("*.h5"))]
    eps = assign_splits(eps, {f"cmu{s}": sp for s, sp in cmu.SPLIT.items()})
    before = check_no_leakage(eps)
    aug = augment(eps)
    after = check_no_leakage(eps + aug)
    # the check must fail on a planted leak (an augmented child moved to another split)
    bad = aug[0].copy(split="test" if aug[0].split != "test" else "train")
    try:
        check_no_leakage(eps + [bad])
        planted = "not caught"
    except AssertionError:
        planted = "caught"
    res = {"before": before, "after": after, "planted_leak": planted}
    _json(out / "augment.json", res)
    return res


def synthetic_run(out: Path = OUT) -> dict:
    """Scripted clips (S0): validate, clean with every arm, resample and retarget one per motion."""
    from robot_learning.agents.motion_team import run_arm

    _quiet()
    eps = [
        synthetic.make_episode(m, p, duration_s=3.0, fps=60.0)
        for p in synthetic.PERFORMERS
        for m in synthetic.MOTIONS
    ]
    val = [validate(e).checks_failed for e in eps]
    arms = {a: [r.decision for r in run_arm(a, eps)] for a in ("scripted", "scripted_plus", "team")}
    robot = retarget.make_robot()
    rt = {}
    for m in synthetic.MOTIONS:
        e = resample(
            synthetic.make_episode(m, synthetic.PERFORMERS[0], duration_s=3.0, fps=60.0),
            RETARGET_HZ,
        )
        tg = retarget.make_targets(e, robot)
        q = retarget.ik_retarget(e, robot, tg).q
        g = feasibility.geometric(robot, q, tg)
        rt[m] = {
            "wrist_median_m": float(np.median(g["wrist_err_m"])),
            "retargetable": g["retargetable"],
        }
    res = {
        "clips": len(eps),
        "validator_clean": sum(not v for v in val),
        "accepted": {a: sum(d == "accept" for d in v) for a, v in arms.items()},
        "retarget": rt,
    }
    _json(out / "synthetic.json", res)
    return res


def overlay(clip: str, out_gif: Path, out_png: Path) -> None:
    from .overlay import render
    from .schema import load

    ep = load(EPISODES / f"cmu-{clip}.h5")
    robot = retarget.make_robot()
    store = Path("runs/step6/retarget")
    qs = {}
    for name in ("naive", "ik"):
        p = store / f"{ep.episode_id}.{name}.npy"
        qs[name] = np.load(p) if p.exists() else None
    tg = retarget.make_targets(ep, robot)
    if qs["naive"] is None:
        qs["naive"] = retarget.naive_map(ep, robot, tg)
    if qs["ik"] is None:
        qs["ik"] = retarget.ik_retarget(ep, robot, tg).q
    render(ep, robot, tg, qs, out_gif, out_png)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.motion.prepare")
    ap.add_argument(
        "cmd",
        choices=[
            "fetch",
            "ingest",
            "resample-study",
            "clean-bench",
            "tune",
            "retarget",
            "augment",
            "overlay",
            "synthetic",
            "hand-margin",
        ],
    )
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--clip", default="69_70")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--gif", default="assets/mb6_overlay.gif")
    ap.add_argument("--png", default="assets/mb6_overlay.png")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--reuse", action="store_true", help="tune: re-apply the rule to saved runs")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.cmd == "fetch":
        cmu.fetch()
        cmu.verify()
        print(f"{len(cmu.CLIPS)} clips fetched and verified")
    elif args.cmd == "ingest":
        s = ingest(out)
        print(f"accepted {s['accepted']}/{s['clips']}; {s['by_split']}")
    elif args.cmd == "resample-study":
        r = resample_study(out)
        print(json.dumps(r["cmu_holdout"], indent=1)[:800])
    elif args.cmd == "clean-bench":
        r = clean_bench(args.split, out, args.n)
        for a, s in r["arms"].items():
            print(
                f"{a:15s} {s['correct']}/{s['n']} {s['outcomes']} calls {s['tool_calls_mean']:.1f}"
            )
    elif args.cmd == "retarget":
        r = retarget_split(args.split, out, tuple(args.methods.split(",")))
        for m, s in r["summary"].items():
            print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    elif args.cmd == "hand-margin":
        r = hand_margin_study()
        print("chosen:", r["chosen"], json.dumps(r["test"])[:600])
    elif args.cmd == "tune":
        r = tune(out, reuse=args.reuse)
        print("chosen:", r["chosen"])
    elif args.cmd == "augment":
        print(augment_report(out))
    elif args.cmd == "overlay":
        overlay(args.clip, Path(args.gif), Path(args.png))
        print(f"wrote {args.gif} and {args.png}")
    elif args.cmd == "synthetic":
        print(synthetic_run(out))
    print(f"[{time.perf_counter() - t0:.1f} s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
