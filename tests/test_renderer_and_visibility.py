"""Tests for 2x supersampled cluster rendering and programmatic visibility checks."""

from PIL import Image

from clusterbench.can_generator import generate_can_state
from clusterbench.renderer import FINAL_HEIGHT, FINAL_WIDTH, render_cluster
from clusterbench.schema import (
    BoundingBox,
    DifficultyTier,
    LayoutVariant,
    PerturbationType,
)
from clusterbench.validator import verify_image_visibility


def test_all_layouts_and_perturbations_pass_visibility(tmp_path):
    idx = 0
    for layout in LayoutVariant:
        for pert in PerturbationType:
            idx += 1
            state = generate_can_state(
                f"r_{idx}",
                seed=700 + idx,
                difficulty=DifficultyTier.HARD,
                layout=layout,
                perturbation=pert,
            )
            out = tmp_path / f"{layout.value}_{pert.value}.png"
            img, boxes = render_cluster(state, output_path=out)
            assert out.exists()
            assert img.size == (FINAL_WIDTH, FINAL_HEIGHT)
            proof = verify_image_visibility(img, boxes)
            assert proof.passed, f"Failed visibility on {layout.value}/{pert.value}: {proof.failure_reasons}"
            assert proof.max_iou_overlap <= 0.01


def test_visibility_validator_rejects_blank_or_overlapping_regions():
    blank = Image.new("RGB", (FINAL_WIDTH, FINAL_HEIGHT), (20, 20, 20))
    boxes = [
        BoundingBox(label="a", category="telltale", x1=100, y1=20, x2=140, y2=60),
        BoundingBox(label="b", category="telltale", x1=110, y1=20, x2=150, y2=60),
    ]
    proof = verify_image_visibility(blank, boxes)
    assert not proof.passed
    assert any("Low visibility" in r for r in proof.failure_reasons)
    assert any("overlap" in r.lower() for r in proof.failure_reasons)
