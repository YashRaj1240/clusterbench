"""Tests for offline evaluation baselines, analytics summary, charts, and HTML dashboard."""

from clusterbench.analytics import build_html_dashboard, compute_summary, generate_charts
from clusterbench.evaluator import (
    OracleEvaluator,
    SimpleCVHeuristicBaseline,
    TextOnlyBlindBaseline,
    evaluate_tasks,
)
from clusterbench.task_factory import generate_dataset


def test_end_to_end_analytics_and_dashboard(tmp_path):
    tasks, val_report = generate_dataset(tmp_path, tasks_per_family=2, base_seed=1100)
    preds = []
    for ev in (OracleEvaluator(), TextOnlyBlindBaseline(), SimpleCVHeuristicBaseline()):
        preds.extend(evaluate_tasks(tasks, tmp_path, ev))

    summary = compute_summary(tasks, preds)
    assert summary["models"]["symbolic_oracle"]["overall_accuracy"] == 1.0
    assert summary["models"]["text_only_random_baseline"]["overall_accuracy"] < 1.0

    charts = generate_charts(summary, tmp_path / "charts")
    assert len(charts) == 2
    assert all(c.exists() and c.stat().st_size > 1000 for c in charts)

    dash = build_html_dashboard(tmp_path, tasks, preds, summary, val_report)
    assert dash.exists()
    content = dash.read_text(encoding="utf-8")
    assert "ClusterBench" in content
    assert "symbolic_oracle" in content
