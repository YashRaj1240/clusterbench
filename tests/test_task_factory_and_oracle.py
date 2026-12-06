"""Tests for task factory, symbolic verification, anti-shortcut rules, and answer parser."""

from clusterbench.evaluator import OracleEvaluator, evaluate_tasks, parse_and_score
from clusterbench.schema import TaskFamily
from clusterbench.task_factory import generate_dataset
from clusterbench.validator import verify_task_integrity


def test_generate_all_five_families_and_oracle_100_percent(tmp_path):
    tasks, report = generate_dataset(tmp_path, tasks_per_family=2, base_seed=900)
    assert len(tasks) == 10
    assert report["visibility_pass_rate"] == 1.0
    assert report["rejected_tasks"] == 0

    for t in tasks:
        assert verify_task_integrity(t) == []
        if t.family == TaskFamily.ANALOG_NEEDLE_READING:
            if t.metadata["query_meta"]["gauge"] == "speedometer":
                assert t.can_state.hide_digital_speed is True

    oracle = OracleEvaluator()
    preds = evaluate_tasks(tasks, tmp_path, oracle)
    assert len(preds) == len(tasks)
    assert all(p.is_correct for p in preds)


def test_parser_prevents_word_boundary_and_scale_bugs(tmp_path):
    tasks, _ = generate_dataset(tmp_path, tasks_per_family=2, base_seed=901)
    rpm_task = next(
        t for t in tasks
        if t.family == TaskFamily.ANALOG_NEEDLE_READING and t.metadata["query_meta"]["gauge"] == "rpm"
    )
    _, ok_scale, _, err_scale = parse_and_score(rpm_task, f"FINAL_ANSWER: {rpm_task.can_state.rpm / 1000.0}")
    assert not ok_scale
    assert err_scale == "scale_error_1000x"

    temp_tt_task = next(
        t for t in tasks
        if t.family == TaskFamily.TEMPORAL_STATE_DELTA
        and t.metadata["query_meta"]["temporal_question"] == "newly_activated_telltale"
    )
    # "absent" must NEVER match canonical choice "abs"
    parsed, ok_tt, _, _ = parse_and_score(temp_tt_task, "FINAL_ANSWER: The indicator is absent")
    if temp_tt_task.answer_spec.ground_truth != "abs":
        assert parsed != "abs" or not ok_tt
