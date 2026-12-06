"""Multi-family ClusterBench visual task factory and dataset packager."""

from __future__ import annotations

import json
import random
from pathlib import Path

from clusterbench.can_generator import generate_can_state, generate_temporal_pair
from clusterbench.renderer import render_cluster, render_temporal_composite
from clusterbench.schema import (
    TELLTALE_HUMAN_NAMES,
    CANState,
    ClusterTask,
    DifficultyTier,
    FaultType,
    TaskFamily,
    TellTaleColor,
    TellTaleId,
    VisibilityProof,
)
from clusterbench.validator import (
    derive_ground_truth,
    verify_image_visibility,
    verify_task_integrity,
)


def _render_with_visibility_retry(
    state: CANState,
    image_path: Path,
    max_retries: int = 5,
) -> tuple[CANState, object, VisibilityProof]:
    """Render cluster and re-tune glare coordinates if contrast drops below threshold."""
    current = state
    for attempt in range(max_retries):
        img, boxes = render_cluster(current, output_path=image_path)
        proof = verify_image_visibility(img, boxes)
        if proof.passed:
            return current, img, proof
        # Shift glare away from occluded top/center regions on retry
        rng = random.Random(current.seed + 500 + attempt)
        new_pert = current.perturbation.model_copy(
            update={
                "glare_intensity": max(0.15, current.perturbation.glare_intensity * 0.8),
                "glare_center_x_norm": rng.uniform(0.30, 0.70),
                "glare_center_y_norm": rng.uniform(0.45, 0.75),
            }
        )
        current = current.model_copy(update={"perturbation": new_pert})
    return current, img, proof


def _build_question(family: TaskFamily, meta: dict[str, str]) -> str:
    if family == TaskFamily.ANALOG_NEEDLE_READING:
        gauge = meta.get("gauge", "rpm")
        if gauge == "speedometer":
            return (
                "Inspect the analog speedometer dial (note: digital speed readout is disabled). "
                "Read the exact position of the speedometer needle and respond with a single number in km/h "
                "(e.g., 85)."
            )
        return (
            "Inspect the analog tachometer dial (scaled in x1000 RPM). "
            "Read the exact engine speed indicated by the tachometer needle and respond with a single integer "
            "in full RPM (e.g., 2500 for 2.5 on the dial)."
        )

    if family == TaskFamily.TELLTALE_COLOR_COUNTING:
        col = meta.get("target_color", "red").upper()
        return (
            f"Inspect the tell-tale status bar at the top of the instrument cluster. "
            f"Count ONLY the actively illuminated {col} indicator icons "
            "(ignore faint unlit ghost outlines and indicators of any other color). "
            "Respond with a single integer."
        )

    if family == TaskFamily.GAUGE_DIGITAL_DISCREPANCY:
        return (
            "Compare the analog speedometer needle reading against the numeric digital speed display in the cluster. "
            "Does the cluster exhibit an HMI speed discrepancy of 15 km/h or more between the analog needle "
            "and the digital readout? Respond with YES or NO."
        )

    if family == TaskFamily.SAFETY_RULE_COMPLIANCE:
        return (
            "Audit the instrument cluster against automotive HMI safety rules:\n"
            "1) Thermal Rule: If the Coolant Temperature gauge is at or above 115 °C (red zone), "
            "the RED coolant overheat warning icon MUST be illuminated.\n"
            "2) PRNDL Plausibility Rule: If the active gear is P (Park) or R (Reverse), "
            "vehicle speed must NOT exceed 20 km/h.\n"
            "Inspect the coolant gauge, tell-tale icons, PRNDL gear indicator, and speedometer. "
            "Respond with COMPLIANT or FAULTED."
        )

    if family == TaskFamily.TEMPORAL_STATE_DELTA:
        submode = meta.get("temporal_question", "speed_direction")
        if submode == "newly_activated_telltale":
            choices = ", ".join(f"{t.value} ({TELLTALE_HUMAN_NAMES[t]})" for t in TellTaleId)
            return (
                "Compare Frame T0 (top) and Frame T1 (bottom) of the instrument cluster. "
                "Which specific warning or status tell-tale icon became newly illuminated in Frame T1 "
                "that was NOT illuminated in Frame T0? "
                f"Respond with exactly one canonical code from: {choices}."
            )
        return (
            "Compare Frame T0 (top) and Frame T1 (bottom) of the instrument cluster. "
            "Did the vehicle speed increase, decrease, or remain unchanged from T0 to T1? "
            "Respond with exactly one word: INCREASED, DECREASED, or UNCHANGED."
        )

    raise ValueError(f"Unknown task family: {family}")


def generate_dataset(
    output_dir: str | Path,
    tasks_per_family: int = 6,
    base_seed: int = 2026,
) -> tuple[list[ClusterTask], dict[str, object]]:
    """Generate a balanced, visibility-verified, multi-family ClusterBench task suite."""
    out_root = Path(output_dir)
    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    difficulties = [DifficultyTier.EASY, DifficultyTier.MEDIUM, DifficultyTier.HARD]
    tasks: list[ClusterTask] = []
    rejected_count = 0
    repair_count = 0
    task_idx = 0

    for family in TaskFamily:
        for i in range(tasks_per_family):
            task_idx += 1
            seed = base_seed + task_idx * 131
            rng = random.Random(seed)
            difficulty = difficulties[i % len(difficulties)]
            task_id = f"cb_{family.value}_{i + 1:03d}"
            img_path = images_dir / f"{task_id}.png"
            secondary_img_path: Path | None = None
            secondary_state: CANState | None = None
            query_meta: dict[str, str] = {}

            if family == TaskFamily.ANALOG_NEEDLE_READING:
                gauge = "speedometer" if i % 2 == 0 else "rpm"
                query_meta["gauge"] = gauge
                state = generate_can_state(
                    state_id=f"{task_id}_s0",
                    seed=seed,
                    difficulty=difficulty,
                    hide_digital_speed=(gauge == "speedometer"),
                    force_gear="D" if gauge == "speedometer" else None,
                )
                evidence_regions = ["speedometer" if gauge == "speedometer" else "tachometer"]

            elif family == TaskFamily.TELLTALE_COLOR_COUNTING:
                target_color = "red" if i % 2 == 0 else "amber"
                query_meta["target_color"] = target_color
                n_red = rng.randint(1, 5) if target_color == "red" else rng.randint(0, 3)
                n_amb = rng.randint(1, 3) if target_color == "amber" else rng.randint(0, 2)
                state = generate_can_state(
                    state_id=f"{task_id}_s0",
                    seed=seed,
                    difficulty=difficulty,
                    force_red_count=n_red,
                    force_amber_count=n_amb,
                )
                evidence_regions = [t.id.value for t in state.active_telltales()]

            elif family == TaskFamily.GAUGE_DIGITAL_DISCREPANCY:
                inject_mismatch = (i % 2 == 1)
                fault = FaultType.SPEED_NEEDLE_MISMATCH if inject_mismatch else FaultType.NONE
                state = generate_can_state(
                    state_id=f"{task_id}_s0",
                    seed=seed,
                    difficulty=difficulty,
                    hide_digital_speed=False,
                    injected_fault=fault,
                    force_gear="D",
                )
                evidence_regions = ["speedometer", "digital_speed"]

            elif family == TaskFamily.SAFETY_RULE_COMPLIANCE:
                # 50% COMPLIANT (including high-temp WITH icon as hard negative!), 50% FAULTED
                is_fault = (i % 2 == 1)
                if is_fault:
                    fault = (
                        FaultType.MISSING_OVERHEAT_TELLTALE
                        if (i // 2) % 2 == 0
                        else FaultType.PRNDL_SPEED_CONFLICT
                    )
                    state = generate_can_state(
                        state_id=f"{task_id}_s0",
                        seed=seed,
                        difficulty=difficulty,
                        injected_fault=fault,
                    )
                else:
                    # Half of compliant samples deliberately feature >=115°C WITH valid tell-tale!
                    high_coolant_ok = (i // 2) % 2 == 1
                    state = generate_can_state(
                        state_id=f"{task_id}_s0",
                        seed=seed,
                        difficulty=difficulty,
                        injected_fault=FaultType.NONE,
                        force_high_coolant=high_coolant_ok,
                    )
                evidence_regions = ["coolant_gauge", "gear_indicator", "speedometer"]

            else:  # TEMPORAL_STATE_DELTA
                submode = "newly_activated_telltale" if i % 2 == 0 else "speed_direction"
                query_meta["temporal_question"] = submode
                s0, s1, delta_info = generate_temporal_pair(task_id, seed=seed, difficulty=difficulty)
                p0 = images_dir / f"{task_id}_t0.png"
                p1 = images_dir / f"{task_id}_t1.png"
                s0, img0, proof0 = _render_with_visibility_retry(s0, p0)
                s1, img1, proof1 = _render_with_visibility_retry(s1, p1)
                render_temporal_composite(img0, img1, img_path)
                state = s0
                secondary_state = s1
                secondary_img_path = p1
                # Combined conservative visibility proof across T0 and T1
                proof = VisibilityProof(
                    passed=(proof0.passed and proof1.passed),
                    min_contrast_delta=min(proof0.min_contrast_delta, proof1.min_contrast_delta),
                    min_contrast_ratio=min(proof0.min_contrast_ratio, proof1.min_contrast_ratio),
                    max_iou_overlap=max(proof0.max_iou_overlap, proof1.max_iou_overlap),
                    checked_regions=proof0.checked_regions + proof1.checked_regions,
                    failure_reasons=proof0.failure_reasons + proof1.failure_reasons,
                )
                query_meta.update(delta_info)
                evidence_regions = ["telltale_strip", "speedometer", "digital_speed"]

            if family != TaskFamily.TEMPORAL_STATE_DELTA:
                orig_glare = state.perturbation.glare_intensity
                state, _, proof = _render_with_visibility_retry(state, img_path)
                if state.perturbation.glare_intensity != orig_glare:
                    repair_count += 1

            answer_spec = derive_ground_truth(
                family=family,
                state=state,
                secondary_state=secondary_state,
                query_meta=query_meta,
            )
            question = _build_question(family, query_meta)

            task = ClusterTask(
                task_id=task_id,
                family=family,
                difficulty=difficulty,
                perturbation=state.perturbation.perturbation,
                layout=state.layout,
                image_path=str(img_path.relative_to(out_root).as_posix()),
                secondary_image_path=(
                    str(secondary_img_path.relative_to(out_root).as_posix())
                    if secondary_img_path is not None
                    else None
                ),
                question=question,
                answer_spec=answer_spec,
                can_state=state,
                secondary_can_state=secondary_state,
                visibility_proof=proof,
                evidence_regions=evidence_regions,
                metadata={"query_meta": query_meta},
            )

            issues = verify_task_integrity(task)
            if issues:
                rejected_count += 1
                raise RuntimeError(f"Task integrity check failed for {task_id}: {issues}")

            tasks.append(task)

    # Save JSONL tasks & validation summary
    tasks_jsonl = out_root / "tasks.jsonl"
    with tasks_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for t in tasks:
            fh.write(t.model_dump_json() + "\n")

    family_counts: dict[str, int] = {}
    diff_counts: dict[str, int] = {}
    perturb_counts: dict[str, int] = {}
    min_delta = min(t.visibility_proof.min_contrast_delta for t in tasks) if tasks else 0.0
    max_iou = max(t.visibility_proof.max_iou_overlap for t in tasks) if tasks else 0.0

    for t in tasks:
        family_counts[t.family.value] = family_counts.get(t.family.value, 0) + 1
        diff_counts[t.difficulty.value] = diff_counts.get(t.difficulty.value, 0) + 1
        perturb_counts[t.perturbation.value] = perturb_counts.get(t.perturbation.value, 0) + 1

    validation_summary = {
        "total_tasks": len(tasks),
        "rejected_tasks": rejected_count,
        "visibility_auto_repairs": repair_count,
        "visibility_pass_rate": 1.0 if tasks else 0.0,
        "min_contrast_delta_across_dataset": round(min_delta, 2),
        "max_iou_overlap_across_dataset": round(max_iou, 4),
        "family_distribution": family_counts,
        "difficulty_distribution": diff_counts,
        "perturbation_distribution": perturb_counts,
        "ground_truth_method": "Deterministic symbolic CAN-state oracle (0 VLM calls)",
    }

    (out_root / "validation_report.json").write_text(
        json.dumps(validation_summary, indent=2),
        encoding="utf-8",
    )

    return tasks, validation_summary


def load_tasks(dataset_dir: str | Path) -> list[ClusterTask]:
    tasks_file = Path(dataset_dir) / "tasks.jsonl"
    tasks: list[ClusterTask] = []
    with tasks_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                tasks.append(ClusterTask.model_validate_json(line))
    return tasks
