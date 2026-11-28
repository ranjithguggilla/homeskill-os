"""python -m robot_learning.analyst {build-db,findings,ask,eval-sql}

build-db   merge telemetry, dynamics evaluations and system identification into one DuckDB
findings   tested findings on which parameters drive falls (reports/step3/findings.json)
ask        answer one question with the SQL assistant, printing the validated SQL
eval-sql   execution accuracy of the grounded parser and the keyword baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robot_learning.common.paths import REPORTS, RUNS

DB = REPORTS / "step3" / "analysis.duckdb"
QUESTIONS = Path(__file__).with_name("labelled_questions.json")
STEP3_RUNS = [f"hs_dr_kl-s{s}" for s in range(3)] + [f"hs_unified_kl-s{s}" for s in range(3)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m robot_learning.analyst",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-db")
    b.add_argument("--runs-root", default=str(RUNS))
    b.add_argument("--out", default=str(DB))
    b.add_argument("--sysid", default=str(REPORTS / "step3" / "sysid.json"))
    f = sub.add_parser("findings")
    f.add_argument("--db", default=str(DB))
    f.add_argument("--out", default=str(REPORTS / "step3" / "findings.json"))
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--db", default=str(DB))
    a.add_argument("--parser", choices=["grounded", "keyword"], default="grounded")
    e = sub.add_parser("eval-sql")
    e.add_argument("--db", default=str(DB))
    e.add_argument("--split", choices=["dev", "test", "all"], default="all")
    e.add_argument("--out", default=str(REPORTS / "step3" / "sql_eval.json"))
    args = ap.parse_args(argv)

    if args.cmd == "build-db":
        from robot_learning.analyst.database import build

        runs = STEP3_RUNS + ["hs-baseline-pd_hold"]
        path = build(args.out, args.runs_root, runs, args.sysid)
        print(json.dumps({"db": str(path)}))
        return 0
    if args.cmd == "findings":
        from robot_learning.analyst.findings import narrative, run_all

        result = run_all(args.db)
        result["narrative"] = narrative(result)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        print("\n".join(result["narrative"]))
        print(json.dumps({"tested": result["tested"], "supported": len(result["supported"])}))
        return 0
    if args.cmd == "ask":
        from robot_learning.analyst.sql_assistant import SQLAssistant

        ans = SQLAssistant(args.db, args.parser).ask(args.question)
        print(
            json.dumps(
                {
                    "sql": ans.sql,
                    "refused": ans.refused,
                    "error": ans.error,
                    "columns": ans.columns,
                    "rows": ans.rows[:20] if ans.rows else ans.rows,
                },
                default=str,
                indent=1,
            )
        )
        return 0
    from robot_learning.analyst.sql_assistant import evaluate

    items = json.loads(QUESTIONS.read_text())
    splits = ["dev", "test"] if args.split == "all" else [args.split]
    out = {}
    for split in splits:
        out[split] = {p: evaluate(args.db, items[split], p) for p in ("grounded", "keyword")}
        print(split, {p: round(r["execution_accuracy"], 3) for p, r in out[split].items()})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
