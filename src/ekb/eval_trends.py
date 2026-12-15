"""Run-over-run evaluation trend for Databricks SQL, built on ``gold_eval_results``.

The quality gate in ``05_evaluation`` only checks fixed floors, so a metric can slide from
0.98 to 0.86 over a few runs without failing the job. Two views close that gap:

* ``gold_eval_trend`` — one row per run and metric with the previous value, a baseline
  (mean of up to ``BASELINE_RUNS`` earlier runs), the delta to it and a ``verdict``:
  ``below_floor``, ``regressed``, ``ok`` or ``no_baseline``. Long format, so one line chart
  with ``metric`` as the series covers every metric.
* ``gold_eval_question_flips`` — the questions whose pass / fail result changed between the
  two latest runs, i.e. what to open first when a metric regressed.

Runs are only compared with runs over the same number of golden questions: adding harder
questions lowers the averages without the assistant getting worse. The SQL sticks to
constructs shared by Databricks SQL and SQLite, so the unit tests execute the real queries.
"""
from __future__ import annotations

from dataclasses import dataclass

BASELINE_RUNS = 5


@dataclass(frozen=True)
class TrendMetric:
    name: str
    expr: str                    # aggregate over the rows of one run
    tolerance: float             # allowed drop below the baseline
    floor: float | None = None   # hard minimum, same value as the notebook's quality gate


def _avg(column: str, top: float) -> str:
    # pandas turns missing scores into NaN; NaN sorts above every number in Spark, so the upper
    # bound drops it (AVG would otherwise return NaN for the whole run).
    return f"AVG(CASE WHEN {column} <= {top} THEN {column} END)"


def _share(column: str) -> str:
    return f"AVG(CASE WHEN {column} IS NULL THEN NULL WHEN {column} THEN 1.0 ELSE 0.0 END)"


TREND_METRICS: tuple[TrendMetric, ...] = (
    TrendMetric("refusal_accuracy", _share("refusal_ok"), 0.03, floor=0.85),
    TrendMetric("answer_correctness", _avg("correctness", 1), 0.05),
    TrendMetric("citation_accuracy", _share("citation_ok"), 0.05),
    TrendMetric("mean_groundedness", _avg("groundedness", 1), 0.05),
    TrendMetric("judge_faithfulness", _avg("judge_faithfulness", 5), 0.25),   # 1-5 scale
    TrendMetric("judge_relevance", _avg("judge_relevance", 5), 0.25),
)


def eval_trend_sql(table: str, metrics: tuple[TrendMetric, ...] = TREND_METRICS,
                   baseline_runs: int = BASELINE_RUNS) -> str:
    """SELECT returning one row per (run, metric) with baseline, delta and verdict."""
    if not metrics:
        raise ValueError("at least one metric is required")
    if baseline_runs < 1:
        raise ValueError("baseline_runs must be >= 1")
    aggregates = ",\n    ".join(f"{m.expr} AS {m.name}" for m in metrics)
    long_rows = "\n  UNION ALL\n".join(
        f"  SELECT run_id, run_ts, n_questions, '{m.name}' AS metric, {m.name} AS value, "
        f"{m.tolerance} AS tolerance, {'NULL' if m.floor is None else m.floor} AS floor_value FROM runs"
        for m in metrics)
    window = "PARTITION BY metric, n_questions ORDER BY run_ts, run_id"
    return f"""WITH runs AS (
  SELECT run_id, MAX(evaluated_at) AS run_ts, COUNT(DISTINCT id) AS n_questions,
    {aggregates}
  FROM {table}
  GROUP BY run_id
),
long_metrics AS (
{long_rows}
),
compared AS (
  SELECT *,
    LAG(value) OVER ({window}) AS previous_value,
    AVG(value) OVER ({window} ROWS BETWEEN {baseline_runs} PRECEDING AND 1 PRECEDING) AS baseline
  FROM long_metrics
  WHERE value IS NOT NULL
)
SELECT run_id, run_ts, n_questions, metric,
  ROUND(value, 4) AS value,
  ROUND(previous_value, 4) AS previous_value,
  ROUND(baseline, 4) AS baseline,
  ROUND(value - baseline, 4) AS delta,
  CASE
    WHEN value < floor_value THEN 'below_floor'
    WHEN baseline IS NULL THEN 'no_baseline'
    WHEN ROUND(baseline - value, 6) > tolerance THEN 'regressed'
    ELSE 'ok'
  END AS verdict
FROM compared"""


def question_flips_sql(table: str) -> str:
    """SELECT returning questions that were broken or fixed between the two latest runs.

    A question passes when the assistant answered / refused as expected and, for answerable
    questions, cited a relevant document. Questions present in only one run are ignored.
    """
    return f"""WITH runs AS (
  SELECT run_id, ROW_NUMBER() OVER (ORDER BY MAX(evaluated_at) DESC, run_id DESC) AS age
  FROM {table}
  GROUP BY run_id
),
graded AS (
  SELECT runs.age, r.run_id, r.id, r.question, r.status,
    CASE WHEN r.refusal_ok AND (r.citation_ok IS NULL OR r.citation_ok) THEN 1 ELSE 0 END AS passed
  FROM {table} r JOIN runs ON r.run_id = runs.run_id
  WHERE runs.age <= 2
)
SELECT cur.id, cur.question,
  CASE WHEN cur.passed = 1 THEN 'fixed' ELSE 'broken' END AS change,
  prev.status AS previous_status, cur.status AS current_status,
  prev.run_id AS previous_run_id, cur.run_id AS current_run_id
FROM graded cur JOIN graded prev ON cur.id = prev.id AND cur.age = 1 AND prev.age = 2
WHERE cur.passed <> prev.passed"""


def create_view_sql(view: str, query: str, comment: str) -> str:
    escaped = comment.replace("\\", "\\\\").replace("'", "\\'")
    return f"CREATE OR REPLACE VIEW {view}\nCOMMENT '{escaped}'\nAS {query}"


def trend_view_statements(settings) -> list[str]:
    """DDL for both views in the configured schema; safe to rerun after every evaluation."""
    source = settings.table("gold_eval_results")
    return [
        create_view_sql(settings.table("gold_eval_trend"), eval_trend_sql(source),
                        "Evaluation metrics per run with rolling baseline, delta and regression verdict"),
        create_view_sql(settings.table("gold_eval_question_flips"), question_flips_sql(source),
                        "Golden questions broken or fixed between the two latest evaluation runs"),
    ]
