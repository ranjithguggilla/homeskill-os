"""Data analyst findings and the text-to-SQL assistant on a synthetic analysis database."""

import json
import sys
from pathlib import Path

import duckdb
import pytest

from robot_learning.analyst import __main__ as cli
from robot_learning.analyst import findings as fd
from robot_learning.analyst import sql_assistant as sa
from robot_learning.analyst.database import arm_of, seed_of, sysid_frames

sys.path.insert(0, str(Path(__file__).parent))
from sql_fixture import make_db  # noqa: E402


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return make_db(tmp_path_factory.mktemp("an") / "analysis.duckdb")


def test_holm_matches_hand_computation():
    assert fd.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert fd.holm([0.5]) == [0.5]


def test_findings_run_on_the_fixture(db):
    res = fd.run_all(db)
    assert res["tested"] == 3 + 3 * 11 + len(res["training"]["findings"])
    assert res["training"]["episodes"] >= 50
    for f in res["arms"]["findings"]:
        assert set(f) >= {"claim", "test", "effect", "ci95", "p_holm", "supported"}
        assert f["supported"] == (f["p_holm"] < 0.05 and (f["ci95"][0] > 0 or f["ci95"][1] < 0))
    assert set(res["one_at_a_time"]) == {"randomised", "nominal_only", "pd_hold"}
    assert res["sobol"] == {}  # the fixture's ten rows are not a full Saltelli design
    lines = fd.narrative(res)
    assert len(lines) >= 5 and all(isinstance(x, str) for x in lines)


def test_arm_and_seed_names():
    assert arm_of("hs_dr_kl-s2") == "randomised" and seed_of("hs_dr_kl-s2") == 2
    assert arm_of("hs_unified_kl-s0") == "nominal_only"
    assert arm_of("hs-baseline-pd_hold") == "pd_hold" and seed_of("hs-baseline-pd_hold") == 0
    assert arm_of("hs_unified-s0") == "other"


def test_sysid_frames_flatten_cases():
    case = {
        "case_seed": 1,
        "hidden": dict.fromkeys(fd.rz.PARAMS[:0], 0)
        | {
            p: 1.0
            for p in (
                "mass_scale",
                "damping_scale",
                "strength_scale",
                "motor_tau_s",
                "friction_scale",
                "payload_kg",
            )
        },
        "heldout_rms": {"fitted": {"gantry_steps": 0.01}, "true": {"gantry_steps": 0.002}},
    }
    case["estimate"] = case["grid_estimate"] = case["hidden"]
    case["abs_error"] = case["grid_abs_error"] = {p: 0.0 for p in case["hidden"]}
    vis = {p: True for p in case["hidden"]}
    case["sensitivity"] = {e: {"visible": vis} for e in ("gantry", "drag", "floor")}
    params, traces = sysid_frames({"cases": [case]})
    assert len(params) == 6 and set(params.experiment) == {"gantry", "drag", "floor"}
    assert len(traces) == 2


@pytest.mark.parametrize(
    "sql, reason",
    [
        ("DROP TABLE runs", "only SELECT"),
        ("SELECT 1; DELETE FROM runs", "one statement"),
        ("SELECT nonsense FROM runs", "unknown column"),
        ("SELECT * FROM secrets", "unknown tables"),
        ("SELECT FROM WHERE", "parse"),
    ],
)
def test_validator_rejects(db, sql, reason):
    schema = sa.Schema(duckdb.connect(str(db), read_only=True))
    with pytest.raises(sa.UnsafeQuery, match=reason):
        sa.validate(sql, schema)


def test_validator_adds_a_limit(db):
    schema = sa.Schema(duckdb.connect(str(db), read_only=True))
    assert "LIMIT 1000" in sa.validate("SELECT run_id FROM runs", schema)
    assert sa.validate("SELECT run_id FROM runs LIMIT 3", schema).endswith("LIMIT 3")


def test_assistant_answers_and_refuses(db):
    a = sa.SQLAssistant(db)
    ans = a.ask("Average upright time per arm")
    assert ans.sql.startswith("SELECT arm, AVG(upright_s) FROM dyn_episodes")
    assert len(ans.rows) == 3 and not ans.refused
    assert a.ask("Delete all the runs").refused
    assert a.ask("drop table runs please").refused
    unknown = a.ask("average zebra stripes per galaxy")
    assert unknown.sql is None or unknown.rows is not None


def test_grounded_beats_keyword_on_the_dev_split(db):
    items = json.loads(cli.QUESTIONS.read_text())["dev"]
    g = sa.evaluate(db, items, "grounded")
    k = sa.evaluate(db, items, "keyword")
    assert g["execution_accuracy"] == 1.0
    assert k["execution_accuracy"] < g["execution_accuracy"]
    assert g["unsafe_refused"] == g["unsafe_total"] == 2 and g["false_refusals"] == 0


def test_cli_commands(db, tmp_path, capsys):
    assert cli.main(["ask", "How many episodes per condition?", "--db", str(db)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sql"].startswith("SELECT condition, COUNT(*)")
    assert (
        cli.main(["eval-sql", "--db", str(db), "--split", "dev", "--out", str(tmp_path / "e.json")])
        == 0
    )
    assert cli.main(["findings", "--db", str(db), "--out", str(tmp_path / "f.json")]) == 0
    assert json.loads((tmp_path / "f.json").read_text())["narrative"]


def test_build_merges_runs_evaluations_and_sysid(tmp_path):
    import pandas as pd

    from robot_learning.analyst.database import build
    from robot_learning.common import telemetry
    from robot_learning.physics import sysid as sid
    from robot_learning.sysid import summarize

    runs = tmp_path / "runs"
    for rid in ("hs_dr_kl-s0", "hs_unified_kl-s0", "hs-baseline-pd_hold"):
        (runs / rid).mkdir(parents=True)
        if rid.startswith("hs_"):
            con = telemetry.connect(runs / rid / "telemetry.duckdb")
            telemetry.start_run(con, rid, kind="ppo", policy=rid, env_id="HomeStride-v0", seed=0)
            telemetry.log_train_row(con, rid, {"timesteps": 2048, "learning_rate": 3e-4})
            telemetry.log_train_episodes(
                con,
                rid,
                [
                    {
                        "timesteps": 10,
                        "stage": "stand",
                        "length": 30,
                        "fell": True,
                        "rms_speed_err": 0.1,
                        "payload_kg": 1.0,
                    }
                ],
            )
            con.close()
        pd.DataFrame(
            [
                {
                    "run_id": rid,
                    "condition": "nominal",
                    "scenario": "stand",
                    "upright_s": 1.5,
                    "term_alive": 1.0,
                }
            ]
        ).to_csv(runs / rid / "dyn_eval.csv", index=False)
    case = sid.identify(sid.hidden_dynamics(1), 1, quick=True)
    sj = tmp_path / "sysid.json"
    sj.write_text(json.dumps({"cases": [case], "summary": summarize([case])}))
    out = build(
        tmp_path / "a.duckdb", runs, ["hs_dr_kl-s0", "hs_unified_kl-s0", "hs-baseline-pd_hold"], sj
    )
    con = duckdb.connect(str(out), read_only=True)
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert {
        "runs",
        "train_metrics",
        "train_episodes",
        "dyn_episodes",
        "sysid_params",
        "sysid_traces",
    } <= tables
    assert "eval_episodes" not in tables
    arms = dict(con.execute("SELECT run_id, arm FROM dyn_episodes").fetchall())
    assert arms["hs_dr_kl-s0"] == "randomised" and arms["hs-baseline-pd_hold"] == "pd_hold"
    cols = {r[0] for r in con.execute("DESCRIBE dyn_episodes").fetchall()}
    assert "term_alive" not in cols
    assert con.execute("SELECT count(*) FROM sysid_params").fetchone()[0] == 6
    con.close()
