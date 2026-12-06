"""`homeskill <command>` dispatches to the python -m robot_learning.<command> modules."""

from __future__ import annotations

import importlib
import sys

COMMANDS = (
    "smoke",
    "train",
    "evaluate",
    "benchmark",
    "dashboard",
    "report_step2",
    "report_step3",
    "report_step4",
    "sysid",
    "export",
    "replay",
    "throughput",
    "report_step5",
    "report_step6",
    "report_step7",
    "report_step8",
)
MODULES = {
    "sweep": "agents.sweep",
    "lab": "agents.lab_server",
    "dynamics": "evaluation.dynamics_eval",
    "analyst": "analyst.__main__",
    "monitor": "deploy.monitor",
    "incident": "deploy.incident",
    "export-dashboard": "deploy.dashboard",
    "asset": "motion.asset",
    "kinematics": "motion.checks",
    "skeleton": "motion.skeleton",
    "assistant": "assistant.evaluate",
    "motion": "motion.prepare",
    "cmu": "motion.cmu",
    "motion-workbench": "agents.motion_server",
    "carry": "motion.carry_bench",
    "carry-render": "motion.carry_render",
    "planner": "planner.evaluate",
    "carry-data": "policies.carry_data",
    "carry-learn": "policies.carry_rl",
    "carry-eval": "evaluation.carry_eval",
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    known = (*COMMANDS, *MODULES)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in known:
        print("usage: homeskill {" + ",".join(known) + "} [options]")
        return 0 if argv[:1] in ([], ["-h"], ["--help"]) else 2
    module = importlib.import_module(f"robot_learning.{MODULES.get(argv[0], argv[0])}")
    if argv[0] in ("lab", "motion-workbench"):
        return module.main()
    return module.main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
