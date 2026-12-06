"""Programmatic visibility proof, contrast auditing, and independent symbolic ground-truth verification."""

from __future__ import annotations

import numpy as np
from PIL import Image

from clusterbench.schema import (
    TELLTALE_HUMAN_NAMES,
    AnswerSpec,
    BoundingBox,
    CANState,
    ClusterTask,
    FaultType,
    TaskFamily,
    TellTaleColor,
    TellTaleId,
    VisibilityProof,
)


def _compute_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, a.width * a.height)
    area_b = max(1, b.width * b.height)
    return inter / float(area_a + area_b - inter)


def verify_image_visibility(
    image: Image.Image,
    regions: list[BoundingBox],
    min_delta: float = 30.0,
    min_ratio: float = 1.9,
) -> VisibilityProof:
    """Verify non-overlap and sufficient post-perturbation luminance contrast on final pixels."""
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    h, w, _ = arr.shape
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]

    checked: list[BoundingBox] = []
    failures: list[str] = []
    min_obs_delta = 255.0
    min_obs_ratio = 99.0

    for box in regions:
        x1, y1 = max(0, box.x1), max(0, box.y1)
        x2, y2 = min(w, box.x2), min(h, box.y2)
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            failures.append(f"Degenerate bounding box for {box.label}")
            checked.append(box.model_copy(update={"visible": False}))
            continue

        patch = lum[y1:y2, x1:x2]
        l_bg = float(np.percentile(patch, 15))
        l_fg = float(np.percentile(patch, 98))
        delta = l_fg - l_bg
        ratio = (l_fg / 255.0 + 0.05) / (l_bg / 255.0 + 0.05)
        is_ok = delta >= min_delta and ratio >= min_ratio

        min_obs_delta = min(min_obs_delta, delta)
        min_obs_ratio = min(min_obs_ratio, ratio)

        if not is_ok:
            failures.append(
                f"Low visibility on {box.label}: delta={delta:.1f} (<{min_delta}), ratio={ratio:.2f} (<{min_ratio})"
            )

        checked.append(
            box.model_copy(
                update={
                    "contrast_delta": round(delta, 2),
                    "contrast_ratio": round(ratio, 2),
                    "visible": is_ok,
                }
            )
        )

    max_iou = 0.0
    for i in range(len(checked)):
        for j in range(i + 1, len(checked)):
            iou = _compute_iou(checked[i], checked[j])
            if iou > max_iou:
                max_iou = iou
            if iou > 0.01:
                failures.append(f"Region overlap IoU={iou:.3f} between {checked[i].label} and {checked[j].label}")

    if not checked:
        min_obs_delta = 0.0
        min_obs_ratio = 0.0
        failures.append("No regions checked")

    return VisibilityProof(
        passed=(len(failures) == 0),
        min_contrast_delta=round(min_obs_delta, 2),
        min_contrast_ratio=round(min_obs_ratio, 2),
        max_iou_overlap=round(max_iou, 4),
        checked_regions=checked,
        failure_reasons=failures,
    )


def derive_ground_truth(
    family: TaskFamily,
    state: CANState,
    secondary_state: CANState | None = None,
    query_meta: dict[str, str] | None = None,
) -> AnswerSpec:
    """Deterministic symbolic ground-truth oracle computed purely from CAN telemetry."""
    meta = query_meta or {}

    if family == TaskFamily.ANALOG_NEEDLE_READING:
        target_gauge = meta.get("gauge", "rpm")
        if target_gauge == "speedometer":
            val = int(round(state.analog_speed_kmh))
            return AnswerSpec(
                answer_type="number",
                ground_truth=val,
                tolerance=5.0,
                explanation=f"Analog speedometer needle points to {val} km/h (digital readout hidden).",
            )
        return AnswerSpec(
            answer_type="number",
            ground_truth=int(state.rpm),
            tolerance=200.0,
            explanation=f"Analog tachometer needle points to {state.rpm} RPM ({state.rpm / 1000.0:.2f} x1000).",
        )

    if family == TaskFamily.TELLTALE_COLOR_COUNTING:
        target_color_str = meta.get("target_color", "red")
        target_color = TellTaleColor(target_color_str)
        matching = state.active_ids_by_color(target_color)
        names = ", ".join(TELLTALE_HUMAN_NAMES[t] for t in matching) or "none"
        return AnswerSpec(
            answer_type="integer",
            ground_truth=len(matching),
            tolerance=0.0,
            explanation=f"Active {target_color.value.upper()} tell-tales ({len(matching)}): {names}.",
        )

    if family == TaskFamily.GAUGE_DIGITAL_DISCREPANCY:
        assert state.digital_speed_kmh is not None, "Digital speed must be shown for discrepancy tasks"
        diff = abs(state.analog_speed_kmh - state.digital_speed_kmh)
        is_fault = diff >= 15.0
        return AnswerSpec(
            answer_type="yes_no",
            ground_truth="YES" if is_fault else "NO",
            allowed_choices=["YES", "NO"],
            explanation=(
                f"Analog={state.analog_speed_kmh:.0f} km/h, Digital={state.digital_speed_kmh} km/h "
                f"(|delta|={diff:.0f} km/h; threshold=15 km/h)."
            ),
        )

    if family == TaskFamily.SAFETY_RULE_COMPLIANCE:
        overheat_missing = (
            state.coolant_temp_c >= 115.0
            and TellTaleId.COOLANT_TEMP not in [t.id for t in state.active_telltales()]
        )
        prndl_conflict = state.gear in ("P", "R") and state.analog_speed_kmh > 20.0
        is_faulted = overheat_missing or prndl_conflict
        reasons: list[str] = []
        if overheat_missing:
            reasons.append(f"Coolant={state.coolant_temp_c}°C >= 115°C without active coolant overheat tell-tale")
        if prndl_conflict:
            reasons.append(f"Gear={state.gear} while speed={state.analog_speed_kmh:.0f} km/h (>20 km/h)")
        if not reasons:
            reasons.append(
                f"Gear={state.gear}, speed={state.analog_speed_kmh:.0f} km/h, coolant={state.coolant_temp_c}°C satisfy safety rules"
            )
        return AnswerSpec(
            answer_type="enum",
            ground_truth="FAULTED" if is_faulted else "COMPLIANT",
            allowed_choices=["COMPLIANT", "FAULTED"],
            explanation="; ".join(reasons),
        )

    if family == TaskFamily.TEMPORAL_STATE_DELTA:
        assert secondary_state is not None, "Temporal task requires secondary CANState T1"
        submode = meta.get("temporal_question", "speed_direction")
        if submode == "newly_activated_telltale":
            on_t0 = {t.id for t in state.active_telltales()}
            on_t1 = {t.id for t in secondary_state.active_telltales()}
            diff_ids = sorted([t.value for t in (on_t1 - on_t0)])
            gt = diff_ids[0] if diff_ids else "none"
            return AnswerSpec(
                answer_type="enum",
                ground_truth=gt,
                allowed_choices=[t.value for t in TellTaleId],
                explanation=f"Tell-tale newly illuminated in T1: {gt}.",
            )
        delta_v = secondary_state.analog_speed_kmh - state.analog_speed_kmh
        if delta_v >= 10.0:
            direction = "INCREASED"
        elif delta_v <= -10.0:
            direction = "DECREASED"
        else:
            direction = "UNCHANGED"
        return AnswerSpec(
            answer_type="enum",
            ground_truth=direction,
            allowed_choices=["INCREASED", "DECREASED", "UNCHANGED"],
            explanation=f"Speed moved from {state.analog_speed_kmh:.0f} km/h (T0) to {secondary_state.analog_speed_kmh:.0f} km/h (T1).",
        )

    raise ValueError(f"Unsupported task family: {family}")


def verify_task_integrity(task: ClusterTask) -> list[str]:
    """Audit a generated ClusterTask for ground-truth consistency, anti-shortcut, and anti-leakage."""
    issues: list[str] = []

    if not task.visibility_proof.passed:
        issues.extend([f"Visibility failure: {r}" for r in task.visibility_proof.failure_reasons])

    recomputed = derive_ground_truth(
        family=task.family,
        state=task.can_state,
        secondary_state=task.secondary_can_state,
        query_meta=task.metadata.get("query_meta", {}),
    )
    if recomputed.ground_truth != task.answer_spec.ground_truth:
        issues.append(
            f"Ground-truth mismatch: stored={task.answer_spec.ground_truth!r} vs recomputed={recomputed.ground_truth!r}"
        )

    # Anti-shortcut checks
    if task.family == TaskFamily.ANALOG_NEEDLE_READING:
        gauge = task.metadata.get("query_meta", {}).get("gauge")
        if gauge == "speedometer" and not task.can_state.hide_digital_speed:
            issues.append("Anti-shortcut violation: digital speed visible during analog speedometer task")

    if task.family == TaskFamily.GAUGE_DIGITAL_DISCREPANCY and task.can_state.digital_speed_kmh is not None:
        diff = abs(task.can_state.analog_speed_kmh - task.can_state.digital_speed_kmh)
        if 2.0 < diff < 18.0:
            issues.append(f"Ambiguous discrepancy delta={diff:.1f} km/h too close to 15 km/h boundary")

    # Anti-leakage check: answer must not literally appear inside question prompt (for numeric readings)
    if task.family == TaskFamily.ANALOG_NEEDLE_READING:
        gt_str = str(task.answer_spec.ground_truth)
        if gt_str in task.question:
            issues.append(f"Text leakage: ground truth {gt_str} appears in question string")

    return issues
