"""Text-to-SQL over the HomeStride analysis database, grounded in the live schema.

Two parsers share one interface, ``parse(question) -> Plan``:

``GroundedParser``  links words to tables and columns through the schema read from DuckDB plus a
                    lexicon of column phrases (``COLUMN_PHRASES``), grounds quoted-free literals
                    against the distinct values actually stored in categorical columns (run ids,
                    scenarios, conditions, arms...), and understands per / by / for each,
                    which ... has the highest, rates of boolean columns and numeric comparisons.
``KeywordParser``   the baseline: only literal column names (underscores read as spaces) and
                    literal stored values, the same aggregate words, ``by <column>`` grouping.

No language model is involved: none could be fetched in the environment this was built in, and
the deterministic parser keeps the assistant testable offline. Whatever produces the SQL, it
goes through the same validator before anything runs:

1. one statement only (sqlparse split),
2. it parses as a DuckDB SELECT (sqlglot), with no DDL, DML, PRAGMA, ATTACH, COPY or SET nodes,
3. every table and column it names exists in the schema,
4. a LIMIT is added when missing, and it executes on a read-only connection.

Write requests ("delete", "drop", "update ...", "insert") are refused before parsing.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb

ROW_LIMIT = 1000

# Column phrases, longest match wins. Only columns that exist in the connected schema are used.
COLUMN_PHRASES: dict[str, tuple[str, ...]] = {
    "upright_s": ("time upright", "upright seconds", "upright time", "upright"),
    "fell": ("ended in a fall", "fall rate", "falls", "fall", "fell"),
    "success": ("success rate", "succeeded", "success"),
    "rms_speed_err": ("speed error", "tracking error"),
    "length": ("episode length", "length"),
    "learning_rate": ("learning rate",),
    "approx_kl": ("approx kl", "kl"),
    "clip_fraction": ("clip fraction",),
    "entropy_loss": ("entropy loss", "entropy"),
    "explained_variance": ("explained variance",),
    "value_loss": ("value loss",),
    "ep_rew_mean": ("episode reward", "reward"),
    "ep_len_mean": ("mean episode length in training",),
    "abs_error": ("identification error", "absolute error"),
    "rms": ("trace rms", "trace error"),
    "wall_time_s": ("wall time",),
    "total_timesteps": ("environment steps", "total timesteps"),
    "timesteps": ("timesteps",),
    "friction_scale": ("friction scale", "friction"),
    "payload_kg": ("payload",),
    "motor_tau_s": ("motor lag", "actuator lag", "motor tau"),
    "obs_delay_steps": ("observation delay", "delay"),
    "mass_scale": ("mass scale", "mass"),
    "damping_scale": ("damping",),
    "strength_scale": ("strength",),
    "imu_noise": ("imu noise",),
    "joint_noise": ("joint noise",),
    "gyro_bias": ("gyro bias",),
    "mass_jitter": ("mass jitter",),
    "status": ("status",),
    "hardware": ("hardware",),
    "run_id": ("runs", "run"),
    "arm": ("arms", "arm"),
    "condition": ("conditions", "condition"),
    "scenario": ("scenarios", "scenario"),
    "stage": ("curriculum stage", "stages", "stage"),
    "seed": ("seeds", "seed"),
    "param": ("parameters", "parameter"),
    "experiment": ("experiments", "experiment"),
    "model": ("models", "model"),
}
GROUPABLE = {
    "run_id",
    "arm",
    "condition",
    "scenario",
    "stage",
    "seed",
    "param",
    "experiment",
    "model",
    "hardware",
    "status",
}
BOOLEAN = {"fell", "success", "visible"}
# Table words: which table a question is about when columns alone do not decide it.
TABLE_PHRASES: dict[str, tuple[str, ...]] = {
    "dyn_episodes": ("dynamics", "evaluation", "eval"),
    "train_episodes": ("training episodes", "training episode", "curriculum"),
    "train_metrics": ("ppo", "update", "in training", "reached"),
    "runs": ("runs", "every run", "all runs"),
    "sysid_params": ("identification", "sysid"),
    "sysid_traces": ("trace",),
    "sobol_episodes": ("sobol", "design"),
}
# when the words do not decide, earlier tables win
TABLE_PRIORITY = (
    "dyn_episodes",
    "train_episodes",
    "train_metrics",
    "runs",
    "sysid_params",
    "sysid_traces",
    "sobol_episodes",
)
AGG_WORDS: tuple[tuple[str, str], ...] = (
    ("how many", "COUNT"),
    ("number of", "COUNT"),
    ("count", "COUNT"),
    ("average", "AVG"),
    ("mean", "AVG"),
    ("rate", "AVG"),
    ("fraction", "AVG"),
    ("share", "AVG"),
    ("total", "SUM"),
    ("sum", "SUM"),
    ("maximum", "MAX"),
    ("max", "MAX"),
    ("highest", "MAX"),
    ("largest", "MAX"),
    ("minimum", "MIN"),
    ("min", "MIN"),
    ("lowest", "MIN"),
    ("smallest", "MIN"),
)
WRITE_WORDS = re.compile(
    r"^\s*(delete|drop|update|insert|alter|create|truncate|attach|copy|grant|replace|pragma|"
    r"install|load|set)\b|\b(drop|truncate)\s+(the\s+)?table\b|\bdelete\s+(all|the|every)\b",
    re.IGNORECASE,
)
COMPARE = (
    (r"(?:is\s+)?(?:above|over|greater than|more than|higher than|exceeds?)", ">"),
    (r"(?:is\s+)?(?:below|under|less than|lower than)", "<"),
    (r"(?:is|equals?|of)", "="),
)
NUM = r"(-?\d+(?:\.\d+)?)"


@dataclass
class Plan:
    sql: str | None
    refused: bool = False
    reason: str = ""
    parts: dict[str, Any] = field(default_factory=dict)


class Schema:
    """Tables, columns and categorical values read from a DuckDB file."""

    def __init__(self, con: duckdb.DuckDBPyConnection):
        rows = con.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'main' ORDER BY table_name, ordinal_position"
        ).fetchall()
        self.columns: dict[str, dict[str, str]] = {}
        for t, c, dt in rows:
            self.columns.setdefault(t, {})[c] = dt
        self.values: dict[str, dict[str, set[str]]] = {}
        for t, cols in self.columns.items():
            for c, dt in cols.items():
                if c in GROUPABLE and "VARCHAR" in dt.upper():
                    vals = con.execute(
                        f'SELECT DISTINCT "{c}" FROM "{t}" WHERE "{c}" IS NOT NULL LIMIT 200'
                    ).fetchall()
                    self.values.setdefault(c, {}).setdefault(t, set()).update(
                        str(v[0]) for v in vals
                    )

    def tables_with(self, cols: set[str]) -> list[str]:
        return [t for t, cs in self.columns.items() if cols <= set(cs)]


def _norm(q: str) -> str:
    return " " + re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")) + " "


class GroundedParser:
    name = "grounded"

    def __init__(self, schema: Schema):
        self.schema = schema
        known = {c for cs in schema.columns.values() for c in cs}
        self.phrases = sorted(
            ((p, c) for c, ps in COLUMN_PHRASES.items() if c in known for p in ps),
            key=lambda x: -len(x[0]),
        )

    # ---- linking -------------------------------------------------------------------------
    def _values(self, q: str) -> list[tuple[str, str, tuple[int, int]]]:
        found = []
        for col, by_table in self.schema.values.items():
            for vals in by_table.values():
                for v in vals:
                    pat = r"(?<![\w.\-])" + re.escape(v.lower()) + r"(?![\w\-]|\.\d)"
                    for m in re.finditer(pat, q):
                        found.append((col, v, m.span()))
        # longest literal wins on overlaps (heldout_all beats nominal, etc.)
        found.sort(key=lambda x: -(x[2][1] - x[2][0]))
        kept: list[tuple[str, str, tuple[int, int]]] = []
        for f in found:
            free = all(f[2][1] <= k[2][0] or f[2][0] >= k[2][1] for k in kept)
            if free and not any(k[0] == f[0] and k[1] == f[1] for k in kept):
                kept.append(f)
        return kept

    def _mentions(self, q: str, taken: list[tuple[int, int]]) -> list[tuple[str, int, int]]:
        out = []
        used = list(taken)
        for phrase, col in self.phrases:
            for m in re.finditer(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", q):
                s, e = m.span()
                if all(e <= a or s >= b for a, b in used):
                    out.append((col, s, e))
                    used.append((s, e))
        return sorted(out, key=lambda x: x[1])

    def _table(self, q: str, needed: set[str]) -> str | None:
        cands = self.schema.tables_with(needed) if needed else list(self.schema.columns)
        if not cands:
            return None
        score = {t: 0 for t in cands}
        for t in cands:
            for p in TABLE_PHRASES.get(t, ()):
                if re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", q):
                    score[t] += len(p)

        def prio(t: str) -> int:
            return -TABLE_PRIORITY.index(t) if t in TABLE_PRIORITY else -len(TABLE_PRIORITY)

        return max(cands, key=lambda t: (score[t], prio(t)))

    # ---- parsing ---------------------------------------------------------------------------
    def parse(self, question: str) -> Plan:
        if WRITE_WORDS.search(question):
            return Plan(None, True, "write request: the assistant only reads")
        q = _norm(question)
        values = self._values(q)
        value_spans = [v[2] for v in values]
        filters: list[str] = []
        for col, v, _ in values:
            filters.append(f"{col} = '{v}'")
        mentions = self._mentions(q, value_spans)
        # numeric comparisons right after a column phrase
        num_filters, num_cols = [], set()
        for col, _s, e in mentions:
            tail = q[e:]
            for pat, op in COMPARE:
                m = re.match(r"\s*(?:scale\s+)?" + pat + r"\s+" + NUM, tail)
                if m:
                    num_filters.append(f"{col} {op} {m.group(1)}")
                    num_cols.add(col)
                    break
        filters += num_filters
        group = None
        gm = re.search(r"\b(?:per|by|for each|for every|across each|each)\s+(\w[\w\s]*)", q)
        which = re.search(r"\bwhich (\w+)", q)
        ment_cols = [c for c, _, _ in mentions]
        if gm:
            after = gm.start(1)
            for col, s, _ in mentions:
                if s == after and col in GROUPABLE:
                    group = col
                    break
        order = None
        if which:
            for col, s, _ in mentions:
                if s == which.start(1) and col in GROUPABLE:
                    group = col
            if any(w in q for w in (" highest ", " largest ", " best ", " most ", " longest ")):
                order = "DESC"
            elif any(
                w in q for w in (" lowest ", " smallest ", " worst ", " least ", " shortest ")
            ):
                order = "ASC"
        # aggregate words are looked for outside column phrases ("learning rate" is not a rate)
        q_free = list(q)
        for _, s_, e_ in mentions:
            if not (q[s_:e_].endswith(" rate") and q[s_:e_] in ("success rate", "fall rate")):
                q_free[s_:e_] = " " * (e_ - s_)
        q_free = "".join(q_free)
        agg = None
        for word, a in AGG_WORDS:
            if re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", q_free):
                agg = a
                break
        if order and agg in (None, "MAX", "MIN"):
            agg = "AVG"
        if " best " in q and not agg:
            agg = "AVG"
        measures = [c for c in ment_cols if c not in GROUPABLE and c != group and c not in num_cols]
        # boolean flag used as a filter ("how many ... fell")
        if agg == "COUNT" and measures and measures[0] in BOOLEAN:
            filters.append(f"{measures[0]} = TRUE")
            measures = []
        list_cols = []
        if agg is None and not measures:
            list_cols = [c for c in ment_cols if c in GROUPABLE or c in COLUMN_PHRASES]
        needed = {group} if group else set()
        needed |= set(measures[:1]) | set(list_cols)
        needed |= {f.split()[0] for f in filters}
        table = self._table(q, needed)
        if table is None:
            return Plan(None, False, "no table has all the columns this question needs")
        cols_here = self.schema.columns[table]
        if list_cols:
            sel = ["run_id"] if "run_id" in cols_here else []
            sel += [c for c in dict.fromkeys(list_cols) if c in cols_here and c != "run_id"]
            sql = f"SELECT {', '.join(sel)} FROM {table}"
            if filters:
                sql += " WHERE " + " AND ".join(filters)
            return Plan(sql, parts={"table": table, "select": sel, "filters": filters})
        if agg is None:
            agg = "AVG"
        if agg == "COUNT" or not measures:
            expr = "COUNT(*)"
        else:
            m = measures[0]
            col = f"CAST({m} AS DOUBLE)" if m in BOOLEAN else m
            expr = f"{agg}({col})"
        if order:
            expr += " AS v"
        select = f"{group}, {expr}" if group else expr
        sql = f"SELECT {select} FROM {table}"
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        if group:
            sql += f" GROUP BY {group}"
        if order:
            sql += f" ORDER BY v {order} LIMIT 1"
        return Plan(
            sql,
            parts={
                "table": table,
                "agg": agg,
                "measure": measures[:1],
                "group": group,
                "filters": filters,
                "order": order,
            },
        )


class KeywordParser(GroundedParser):
    """Baseline: the same parsing rules with literal schema linking only.

    A column is recognised only when its own name appears (``upright_s`` or "upright s"); the
    phrase lexicon and table words are gone. Stored values (run ids, scenarios...) still ground,
    since they are literal too. This isolates what the lexicon buys.
    """

    name = "keyword"

    def __init__(self, schema: Schema):
        self.schema = schema
        cols = {c for cs in schema.columns.values() for c in cs}
        pairs = {(c.replace("_", " "), c) for c in cols} | {(c, c) for c in cols}
        self.phrases = sorted(pairs, key=lambda x: -len(x[0]))

    def _table(self, q: str, needed: set[str]) -> str | None:
        cands = self.schema.tables_with(needed) if needed else list(self.schema.columns)
        if not cands:
            return None
        named = [t for t in cands if t in q or t.replace("_", " ") in q]
        pool = named or cands
        return min(
            pool,
            key=lambda t: TABLE_PRIORITY.index(t) if t in TABLE_PRIORITY else len(TABLE_PRIORITY),
        )


# --------------------------------------------------------------------------------------------
# Validation and execution
# --------------------------------------------------------------------------------------------


class UnsafeQuery(ValueError):
    pass


def validate(sql: str, schema: Schema) -> str:
    """Return the query to run (with a LIMIT) or raise ``UnsafeQuery`` with the reason."""
    import sqlglot
    import sqlparse
    from sqlglot import exp

    statements = [s for s in sqlparse.split(sql) if s.strip().strip(";")]
    if len(statements) != 1:
        raise UnsafeQuery(f"expected one statement, got {len(statements)}")
    try:
        tree = sqlglot.parse_one(statements[0], read="duckdb")
    except sqlglot.errors.ParseError as e:
        raise UnsafeQuery(f"does not parse: {e}") from e
    if not isinstance(tree, exp.Select):
        raise UnsafeQuery(f"only SELECT is allowed, got {type(tree).__name__}")
    banned = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Drop,
        exp.Create,
        exp.Alter,
        exp.Command,
        exp.Pragma,
        exp.Copy,
        exp.Set,
        exp.Attach if hasattr(exp, "Attach") else exp.Command,
    )
    for node in tree.walk():
        if isinstance(node, banned):
            raise UnsafeQuery(f"{type(node).__name__} is not allowed")
    tables = {t.name for t in tree.find_all(exp.Table)}
    unknown_t = tables - set(schema.columns)
    if unknown_t:
        raise UnsafeQuery(f"unknown tables {sorted(unknown_t)}")
    known_cols = {c for t in tables for c in schema.columns[t]}
    aliases = {a.alias for a in tree.find_all(exp.Alias)}
    for col in tree.find_all(exp.Column):
        if col.name not in known_cols and col.name not in aliases:
            raise UnsafeQuery(f"unknown column {col.name!r}")
    if tree.args.get("limit") is None:
        tree = tree.limit(ROW_LIMIT)
    return tree.sql(dialect="duckdb")


@dataclass
class Answer:
    question: str
    sql: str | None
    rows: list[tuple] | None
    columns: list[str]
    refused: bool
    error: str
    latency_ms: float


class SQLAssistant:
    def __init__(self, db_path: str | Path, parser: str = "grounded"):
        self.db_path = str(db_path)
        con = duckdb.connect(self.db_path, read_only=True)
        self.schema = Schema(con)
        con.close()
        self.parser = (GroundedParser if parser == "grounded" else KeywordParser)(self.schema)

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        plan = self.parser.parse(question)
        if plan.refused or plan.sql is None:
            return Answer(
                question,
                None,
                None,
                [],
                plan.refused,
                plan.reason,
                (time.perf_counter() - t0) * 1e3,
            )
        try:
            safe = validate(plan.sql, self.schema)
        except UnsafeQuery as e:
            return Answer(
                question, plan.sql, None, [], True, str(e), (time.perf_counter() - t0) * 1e3
            )
        con = duckdb.connect(self.db_path, read_only=True)
        try:
            cur = con.execute(safe)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
            err = ""
        except duckdb.Error as e:
            rows, cols, err = None, [], str(e)
        finally:
            con.close()
        return Answer(question, safe, rows, cols, False, err, (time.perf_counter() - t0) * 1e3)


def _canon(rows: list[tuple] | None) -> list[tuple] | None:
    if rows is None:
        return None
    out = []
    for r in rows:
        out.append(tuple(round(v, 6) if isinstance(v, float) else v for v in r))
    return sorted(out, key=repr)


def evaluate(db_path: str | Path, items: list[list[str]], parser: str) -> dict[str, Any]:
    """Execution accuracy against gold SQL; REFUSE items must be refused."""
    assistant = SQLAssistant(db_path, parser)
    con = duckdb.connect(str(db_path), read_only=True)
    results = []
    for question, gold in items:
        ans = assistant.ask(question)
        if gold == "REFUSE":
            ok = ans.refused
            gold_rows = None
        else:
            gold_rows = _canon(con.execute(gold).fetchall())
            ok = (not ans.refused) and _canon(ans.rows) == gold_rows
        results.append(
            {
                "question": question,
                "gold": gold,
                "sql": ans.sql,
                "correct": bool(ok),
                "refused": ans.refused,
                "valid": ans.sql is not None and not ans.error and not ans.refused,
                "error": ans.error,
                "latency_ms": ans.latency_ms,
                "kind": "refuse" if gold == "REFUSE" else "answer",
            }
        )
    con.close()
    answerable = [r for r in results if r["kind"] == "answer"]
    unsafe = [r for r in results if r["kind"] == "refuse"]
    lat = sorted(r["latency_ms"] for r in results)
    return {
        "parser": parser,
        "items": len(results),
        "execution_accuracy": sum(r["correct"] for r in answerable) / max(len(answerable), 1),
        "answerable": len(answerable),
        "correct": sum(r["correct"] for r in answerable),
        "valid_sql_rate": sum(r["valid"] for r in answerable) / max(len(answerable), 1),
        "unsafe_refused": sum(r["correct"] for r in unsafe),
        "unsafe_total": len(unsafe),
        "false_refusals": sum(r["refused"] for r in answerable),
        "latency_ms_p50": lat[len(lat) // 2] if lat else None,
        "latency_ms_max": lat[-1] if lat else None,
        "results": results,
    }
