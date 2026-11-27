"""python -m robot_learning.dashboard --db reports/telemetry.duckdb --port 5006"""

from __future__ import annotations

import argparse

from robot_learning.common.paths import TELEMETRY


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - starts a server
    ap = argparse.ArgumentParser(prog="python -m robot_learning.dashboard")
    ap.add_argument("--db", default=str(TELEMETRY))
    ap.add_argument("--port", type=int, default=5006)
    args = ap.parse_args(argv)
    import panel as pn

    from robot_learning.evaluation.dashboard import build_app

    pn.serve(build_app(args.db), port=args.port, show=False, title="HomeStride monitor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
