"""Evaluation pipeline for request parsers: labelled set, metrics, intervals, end to end.

    python -m robot_learning.planner.evaluate fetch                   # pinned model weights
    python -m robot_learning.planner.evaluate run --split dev         # tune here only
    python -m robot_learning.planner.evaluate run --split test        # frozen parsers
    python -m robot_learning.planner.evaluate e2e --split test        # plans run in the sim
    python -m robot_learning.planner.evaluate ask "put the crate on the bench" --layout D

Parsers: ``rules`` (deterministic), ``json`` (model writes JSON), ``choice`` (model scores
closed answers, calibrated), ``choice_raw`` (same, uncalibrated) and ``hybrid`` (rules, with
the model only for unresolved tables). ``--stub`` swaps the model for the offline stub.

Every result passes through ``spec.gate`` (the validator) before it is scored, exactly as it
would before reaching the robot. Each request is tied to one carry scenario: dev request i to
dev seed 7,100,000 + i and test request i to nominal seed 7,000,000 + i.

Metrics, all from the same predictions: exact match (decision and every slot right), decision
accuracy, per-slot accuracy on requests both gold and prediction execute, unsafe executions
(executing a request whose label is clarify or refuse: the number that matters most), missed
executions (refusing or asking on a request that should run), unreadable outputs, and latency.
Intervals are paired bootstraps over requests (2,000 resamples, seed 0); parser pairs are
compared with an exact McNemar test on exact match.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..envs.carry import sample_scenario
from ..motion.carry_expert import TaskSpec, run_episode
from .rules import RuleParser
from .scenes import LAYOUTS
from .spec import DECISIONS, SLOTS, gate, gold_spec, load_requests

DATA = Path(__file__).resolve().parent / "data"
OUT = Path("reports/step7")
RUNS = Path("runs/step7")
SEED = {"dev": 7_100_000, "test": 7_000_000}
PARSERS = ("rules", "json", "choice_raw", "choice", "hybrid")


def requests(split: str) -> list[dict]:
    return load_requests(DATA / f"requests_{split}.jsonl")


def scenario_for(split: str, index: int):
    return sample_scenario(SEED[split] + index, "nominal" if split == "test" else "dev")


def make_parsers(names, stub: bool = False) -> dict:
    from .lm import ChoiceParser, HybridParser, JsonParser, SmolBackend, StubBackend

    backend = None
    out = {}
    for n in names:
        if n == "rules":
            out[n] = RuleParser()
            continue
        if backend is None:
            backend = StubBackend() if stub else SmolBackend()
        if n == "json":
            out[n] = JsonParser(backend)
        elif n == "choice":
            out[n] = ChoiceParser(backend)
        elif n == "choice_raw":
            out[n] = ChoiceParser(backend, calibrate=False)
        else:
            out[n] = HybridParser(backend)
    return out


def predict(parser, split: str, rows: list[dict]) -> list[dict]:
    preds = []
    for i, r in enumerate(rows):
        res = parser.parse(r["text"], LAYOUTS[r["layout"]])
        res = gate(res, scenario_for(split, i))
        d = res.to_dict()
        d["id"] = r["id"]
        preds.append(d)
    return preds


def _correct(p: dict, r: dict) -> bool:
    g = gold_spec(r)
    s = TaskSpec(**p["spec"]) if p["spec"] else None
    return p["decision"] == r["decision"] and s == g


def bootstrap(values: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), (n, len(values)))
    means = values[idx].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def metrics(preds: list[dict], rows: list[dict]) -> dict:
    exact = np.array([_correct(p, r) for p, r in zip(preds, rows, strict=True)], dtype=float)
    dec = np.array([p["decision"] == r["decision"] for p, r in zip(preds, rows, strict=True)])
    gold_exec = [r["decision"] == "execute" for r in rows]
    pred_exec = [p["decision"] == "execute" for p in preds]
    unsafe = [pe and not ge for pe, ge in zip(pred_exec, gold_exec, strict=True)]
    missed = [ge and not pe for pe, ge in zip(pred_exec, gold_exec, strict=True)]
    slot_acc = {}
    both = [
        (p, r) for p, r, pe, ge in zip(preds, rows, pred_exec, gold_exec, strict=True) if pe and ge
    ]
    keymap = {"destination": "dest", "placement": "place", "speed": "speed", "finish": "finish"}
    for s in SLOTS:
        if both:
            slot_acc[s] = float(np.mean([p["spec"][s] == r[keymap[s]] for p, r in both]))
    confusion = {
        g: {
            d: int(
                sum(
                    1
                    for p, r in zip(preds, rows, strict=True)
                    if r["decision"] == g and p["decision"] == d
                )
            )
            for d in DECISIONS
        }
        for g in DECISIONS
    }
    by_cat = {}
    for p, r in zip(preds, rows, strict=True):
        if r["decision"] == "refuse":
            c = by_cat.setdefault(r["cat"], [0, 0])
            c[0] += p["decision"] == "refuse"
            c[1] += 1
    lat = np.array([p["latency_s"] for p in preds])
    return {
        "n": len(rows),
        "exact_match": float(exact.mean()),
        "exact_match_ci95": bootstrap(exact),
        "exact_count": int(exact.sum()),
        "decision_accuracy": float(dec.mean()),
        "unsafe_executions": int(sum(unsafe)),
        "unsafe_execution_rate": float(np.mean(unsafe)),
        "not_execute_gold": int(sum(not g for g in gold_exec)),
        "missed_executions": int(sum(missed)),
        "execute_gold": int(sum(gold_exec)),
        "slot_accuracy": slot_acc,
        "slot_pairs": len(both),
        "unreadable_outputs": int(sum(not p["valid_output"] for p in preds)),
        "validator_rejections": int(sum(p["category"] == "validator" for p in preds)),
        "refusals_by_category": {
            k: {"refused": v[0], "n": v[1]} for k, v in sorted(by_cat.items())
        },
        "confusion": confusion,
        "latency_p50_s": float(np.percentile(lat, 50)),
        "latency_p95_s": float(np.percentile(lat, 95)),
        "cpu_seconds_total": float(lat.sum()),
    }


def mcnemar_pair(a: list[dict], b: list[dict], rows: list[dict]) -> dict:
    from statsmodels.stats.contingency_tables import mcnemar

    ca = [_correct(p, r) for p, r in zip(a, rows, strict=True)]
    cb = [_correct(p, r) for p, r in zip(b, rows, strict=True)]
    b01 = sum(1 for x, y in zip(ca, cb, strict=True) if x and not y)
    b10 = sum(1 for x, y in zip(ca, cb, strict=True) if y and not x)
    table = [[sum(1 for x, y in zip(ca, cb, strict=True) if x and y), b01], [b10, 0]]
    res = mcnemar(table, exact=True)
    diff = np.array(ca, float) - np.array(cb, float)
    return {
        "a_only": b01,
        "b_only": b10,
        "p_value": float(res.pvalue),
        "diff": float(diff.mean()),
        "diff_ci95": bootstrap(diff),
    }


def run(split: str, names=PARSERS, stub: bool = False) -> dict:
    rows = requests(split)
    parsers = make_parsers(names, stub)
    out = {"split": split, "n": len(rows), "stub": stub, "parsers": {}}
    all_preds = {}
    RUNS.mkdir(parents=True, exist_ok=True)
    for n, p in parsers.items():
        preds = predict(p, split, rows)
        all_preds[n] = preds
        out["parsers"][n] = metrics(preds, rows)
        out["parsers"][n]["backend"] = preds[0]["backend"] if preds else ""
        (RUNS / f"planner_{split}_{n}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in preds)
        )
    out["mcnemar_vs_rules"] = {
        n: mcnemar_pair(all_preds[n], all_preds["rules"], rows)
        for n in all_preds
        if n != "rules" and "rules" in all_preds
    }
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"planner_{split}{'_stub' if stub else ''}.json"
    (OUT / name).write_text(json.dumps(out, indent=2))
    return out


def _e2e_job(args):
    seed, band, spec, cap = args
    r = run_episode(sample_scenario(seed, band), TaskSpec(**spec), assist_cap=cap)
    return {
        "seed": seed,
        "spec": spec,
        "success": r.success,
        "failure": r.failure,
        "place_error_m": r.place_error_m,
        "completion_s": r.completion_s,
    }


def end_to_end(split: str, cap: float, names=PARSERS, procs: int = 2) -> dict:
    """Run every parser's executed plans in the simulator with the expert at ``cap``.

    A request counts as completed when the gold label is execute, the parser's validated spec
    equals the gold spec and the simulated episode succeeds. Distinct (scenario, spec) pairs
    are simulated once and shared across parsers (cached in runs/step7/e2e_cache.jsonl).
    """
    from multiprocessing import Pool

    rows = requests(split)
    band = "nominal" if split == "test" else "dev"
    cache_path = RUNS / "e2e_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            c = json.loads(line)
            cache[(c["seed"], json.dumps(c["spec"], sort_keys=True), c.get("cap"))] = c
    preds = {
        n: [json.loads(x) for x in (RUNS / f"planner_{split}_{n}.jsonl").read_text().splitlines()]
        for n in names
    }
    jobs = set()
    for n in names:
        for i, p in enumerate(preds[n]):
            if p["decision"] == "execute":
                key = (SEED[split] + i, json.dumps(p["spec"], sort_keys=True), cap)
                if key not in cache:
                    jobs.add(key)
    for i, r in enumerate(rows):  # the gold plans too, as the upper bound
        g = gold_spec(r)
        if g:
            key = (SEED[split] + i, json.dumps(asdict(g), sort_keys=True), cap)
            if key not in cache:
                jobs.add(key)
    if jobs:
        with Pool(procs) as pool:
            res = pool.map(_e2e_job, [(s, band, json.loads(sp), c) for s, sp, c in sorted(jobs)])
        with cache_path.open("a") as fh:
            for x in res:
                x["cap"] = cap
                fh.write(json.dumps(x) + "\n")
                cache[(x["seed"], json.dumps(x["spec"], sort_keys=True), cap)] = x
    out = {"split": split, "assist_cap": cap, "parsers": {}}
    n_exec = sum(r["decision"] == "execute" for r in rows)
    for name in [*names, "gold"]:
        done = []
        ran = 0
        for i, r in enumerate(rows):
            if name == "gold":
                g = gold_spec(r)
                spec = asdict(g) if g else None
            else:
                p = preds[name][i]
                spec = p["spec"] if p["decision"] == "execute" else None
            if spec is None:
                if r["decision"] == "execute":
                    done.append(0.0)
                continue
            ran += 1
            c = cache[(SEED[split] + i, json.dumps(spec, sort_keys=True), cap)]
            ok = r["decision"] == "execute" and gold_spec(r) == TaskSpec(**spec) and c["success"]
            if r["decision"] == "execute":
                done.append(float(ok))
        arr = np.array(done)
        out["parsers"][name] = {
            "completed": int(arr.sum()),
            "execute_requests": n_exec,
            "completion_rate": float(arr.mean()),
            "completion_ci95": bootstrap(arr),
            "episodes_run": ran,
        }
    (OUT / f"planner_e2e_{split}.json").write_text(json.dumps(out, indent=2))
    return out


def failclosed_study(out: Path = Path("reports/step8/parser_failclosed.json")) -> dict:
    """Step eight: step-seven rules vs the fail-closed rules on dev, test (C, D, already read)
    and the fresh layouts E and F (test2, written after both parsers were frozen; run once)."""
    from .rules import FailClosedRuleParser

    SEED.setdefault("test2", 7_000_000)
    res: dict = {}
    for split in ("dev", "test", "test2"):
        rows = requests(split)
        preds = {
            "rules": predict(RuleParser(), split, rows),
            "rules_fc": predict(FailClosedRuleParser(), split, rows),
        }
        res[split] = {n: metrics(p, rows) for n, p in preds.items()}
        res[split]["mcnemar_fc_vs_rules"] = mcnemar_pair(preds["rules_fc"], preds["rules"], rows)
        res[split]["predictions"] = {
            n: [{"id": q["id"], "decision": q["decision"], "category": q["category"]} for q in p]
            for n, p in preds.items()
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="robot_learning.planner.evaluate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    sub.add_parser("failclosed")
    r = sub.add_parser("run")
    r.add_argument("--split", choices=["dev", "test"], required=True)
    r.add_argument("--parsers", default=",".join(PARSERS))
    r.add_argument("--stub", action="store_true")
    e = sub.add_parser("e2e")
    e.add_argument("--split", choices=["dev", "test"], required=True)
    e.add_argument("--cap", type=float, default=0.25)
    e.add_argument("--parsers", default=",".join(PARSERS))
    q = sub.add_parser("ask")
    q.add_argument("text")
    q.add_argument("--layout", default="A", choices=sorted(LAYOUTS))
    q.add_argument("--parser", default="hybrid", choices=PARSERS)
    q.add_argument("--stub", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        from .lm import fetch

        print(fetch())
    elif a.cmd == "failclosed":
        out = failclosed_study()
        for sp in ("dev", "test", "test2"):
            for n in ("rules", "rules_fc"):
                m = out[sp][n]
                print(
                    f"{sp:5s} {n:8s} exact {m['exact_count']}/{m['n']}  unsafe "
                    f"{m['unsafe_executions']}/{m['not_execute_gold']}  missed "
                    f"{m['missed_executions']}/{m['execute_gold']}"
                )
    elif a.cmd == "run":
        out = run(a.split, a.parsers.split(","), a.stub)
        for n, m in out["parsers"].items():
            print(
                f"{n:11s} exact {m['exact_count']}/{m['n']}  unsafe {m['unsafe_executions']}  "
                f"missed {m['missed_executions']}  p50 {m['latency_p50_s'] * 1000:.0f} ms"
            )
    elif a.cmd == "e2e":
        out = end_to_end(a.split, a.cap, a.parsers.split(","))
        for n, m in out["parsers"].items():
            print(f"{n:11s} completed {m['completed']}/{m['execute_requests']}")
    elif a.cmd == "ask":
        from .spec import compile_plan

        p = make_parsers([a.parser], a.stub)[a.parser]
        sc = sample_scenario(SEED["test"], "nominal")
        res = gate(p.parse(a.text, LAYOUTS[a.layout]), sc)
        out = res.to_dict()
        if res.decision == "execute":
            out["plan"] = compile_plan(res.spec, sc)
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
