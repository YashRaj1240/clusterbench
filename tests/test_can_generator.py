"""Tests for physically grounded CAN telemetry and fault-injection engine."""

from clusterbench.can_generator import generate_can_state, generate_temporal_pair
from clusterbench.schema import DifficultyTier, FaultType, TellTaleColor, TellTaleId


def test_coherent_park_and_normal_drive():
    park = generate_can_state("p0", seed=101, force_gear="P")
    assert park.analog_speed_kmh == 0.0
    assert park.digital_speed_kmh == 0

    drive = generate_can_state("d0", seed=102, force_gear="D", hide_digital_speed=True)
    assert drive.analog_speed_kmh >= 20.0
    assert drive.digital_speed_kmh is None


def test_fault_injections_satisfy_constraints():
    mismatch = generate_can_state("f1", seed=201, injected_fault=FaultType.SPEED_NEEDLE_MISMATCH)
    assert mismatch.digital_speed_kmh is not None
    assert abs(mismatch.analog_speed_kmh - mismatch.digital_speed_kmh) >= 20.0

    overheat = generate_can_state("f2", seed=202, injected_fault=FaultType.MISSING_OVERHEAT_TELLTALE)
    assert overheat.coolant_temp_c >= 115.0
    assert TellTaleId.COOLANT_TEMP not in [t.id for t in overheat.active_telltales()]

    prndl = generate_can_state("f3", seed=203, injected_fault=FaultType.PRNDL_SPEED_CONFLICT)
    assert prndl.gear in ("P", "R")
    assert prndl.analog_speed_kmh > 20.0


def test_exact_color_counts():
    state = generate_can_state("c0", seed=301, force_red_count=3, force_amber_count=2)
    assert len(state.active_ids_by_color(TellTaleColor.RED)) == 3
    assert len(state.active_ids_by_color(TellTaleColor.AMBER)) == 2


def test_temporal_pair_adds_one_telltale_and_preserves_layout():
    t0, t1, info = generate_temporal_pair("tmp1", seed=401, difficulty=DifficultyTier.HARD)
    assert t0.layout == t1.layout
    assert t0.theme == t1.theme
    on0 = {t.id for t in t0.active_telltales()}
    on1 = {t.id for t in t1.active_telltales()}
    assert len(on1 - on0) == 1
    assert info["newly_activated_telltale"] == next(iter(on1 - on0)).value
