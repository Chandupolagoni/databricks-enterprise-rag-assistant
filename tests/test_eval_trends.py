import sqlite3

import pytest

from ekb.config import Settings
from ekb.eval_trends import TREND_METRICS, create_view_sql, eval_trend_sql, question_flips_sql, trend_view_statements

COLS = ("run_id", "evaluated_at", "id", "question", "status", "refusal_ok", "citation_ok", "correctness",
        "groundedness", "judge_faithfulness", "judge_relevance")


def _run(day, passes, n=10, correctness=1.0):
    """``n`` answerable questions, the first ``passes`` of which were answered with a good citation."""
    return [(f"run{day}", f"2026-12-{day:02d}", f"q{i}", f"question {i}", "answered" if i < passes else "no_context",
             i < passes, i < passes, correctness, 0.9, 5, 4) for i in range(n)]


def _query(sql, rows):
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute(f"CREATE TABLE results ({', '.join(COLS)})")
    con.executemany(f"INSERT INTO results VALUES ({', '.join('?' * len(COLS))})", rows)
    return [dict(r) for r in con.execute(sql)]


def _trend(rows, metric, **kw):
    out = [r for r in _query(eval_trend_sql("results", **kw), rows) if r["metric"] == metric]
    return sorted(out, key=lambda r: r["run_ts"])


def test_drop_above_the_floor_is_flagged_as_regression():
    rows = _run(1, 10) + _run(2, 10) + _run(3, 9)
    trend = _trend(rows, "refusal_accuracy")
    assert [r["verdict"] for r in trend] == ["no_baseline", "ok", "regressed"]
    assert trend[-1]["value"] == 0.9 and trend[-1]["previous_value"] == 1.0 and trend[-1]["delta"] == -0.1


def test_floor_applies_even_without_a_baseline():
    assert _trend(_run(1, 8), "refusal_accuracy")[0]["verdict"] == "below_floor"


def test_slow_slide_is_caught_by_baseline_not_by_previous_run():
    values = [1.0, 1.0, 0.96, 0.93]   # each step is within the 0.05 tolerance
    rows = [r for d, v in enumerate(values, 1) for r in _run(d, 10, correctness=v)]
    last = _trend(rows, "answer_correctness")[-1]
    assert last["previous_value"] - last["value"] < 0.05 and last["verdict"] == "regressed"


def test_drop_equal_to_the_tolerance_is_ok():
    rows = _run(1, 10, correctness=1.0) + _run(2, 10, correctness=0.95)
    assert _trend(rows, "answer_correctness")[-1]["verdict"] == "ok"


def test_baseline_window_is_limited():
    rows = [r for d, v in enumerate([0.2, 0.9, 0.9], 1) for r in _run(d, 10, correctness=v)]
    assert _trend(rows, "answer_correctness", baseline_runs=1)[-1]["baseline"] == 0.9


def test_runs_over_a_different_golden_set_size_are_not_compared():
    trend = _trend(_run(1, 10) + _run(2, 18, n=20), "refusal_accuracy")
    assert [r["verdict"] for r in trend] == ["no_baseline", "no_baseline"]


def test_missing_scores_are_skipped():
    refusal_row = ("run1", "2026-12-01", "q99", "restricted", "no_context", True, None, None, None, None, None)
    rows = _run(1, 10) + [refusal_row]
    assert _trend(rows, "citation_accuracy")[0]["value"] == 1.0
    assert _trend(rows, "judge_faithfulness")[0]["value"] == 5
    # infinity stands in for Spark's NaN, which also compares greater than every number
    nan_like = refusal_row[:7] + (float("inf"),) + refusal_row[8:]
    assert _trend(_run(1, 10) + [nan_like], "answer_correctness")[0]["value"] == 1.0


def test_question_flips_compare_only_the_two_latest_runs():
    latest = _run(3, 10)
    latest[0] = latest[0][:6] + (False,) + latest[0][7:]   # q0: still answered, citation now wrong
    flips = {r["id"]: r for r in _query(question_flips_sql("results"), _run(1, 2) + _run(2, 9) + latest)}
    assert {k: v["change"] for k, v in flips.items()} == {"q0": "broken", "q9": "fixed"}
    assert flips["q9"]["previous_status"] == "no_context" and flips["q9"]["previous_run_id"] == "run2"


def test_view_statements_and_validation():
    trend, flips = trend_view_statements(Settings(catalog="c", schema="s"))
    assert trend.startswith("CREATE OR REPLACE VIEW c.s.gold_eval_trend") and "FROM c.s.gold_eval_results" in trend
    assert flips.startswith("CREATE OR REPLACE VIEW c.s.gold_eval_question_flips")
    assert all(f"'{m.name}' AS metric" in trend for m in TREND_METRICS)
    assert "COMMENT 'it\\'s'" in create_view_sql("v", "SELECT 1", "it's")
    with pytest.raises(ValueError):
        eval_trend_sql("results", metrics=())
    with pytest.raises(ValueError):
        eval_trend_sql("results", baseline_runs=0)
