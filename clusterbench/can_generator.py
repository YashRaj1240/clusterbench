"""Physically grounded CAN telemetry state & HMI fault-injection generator."""

from __future__ import annotations

import random

from clusterbench.schema import (
    TELLTALE_DEFAULT_COLORS,
    CANState,
    ClusterTheme,
    DifficultyTier,
    FaultType,
    LayoutVariant,
    MFDTelemetry,
    PerturbationConfig,
    PerturbationType,
    TellTaleColor,
    TellTaleId,
    TellTaleState,
)


def make_perturbation(
    rng: random.Random,
    difficulty: DifficultyTier,
    force_perturbation: PerturbationType | None = None,
) -> PerturbationConfig:
    """Create environmental / optical perturbation parameters calibrated by difficulty."""
    if force_perturbation is not None:
        p_type = force_perturbation
    elif difficulty == DifficultyTier.EASY:
        p_type = PerturbationType.CLEAN
    elif difficulty == DifficultyTier.MEDIUM:
        p_type = rng.choice(
            [PerturbationType.SUN_GLARE, PerturbationType.NIGHT_DIM, PerturbationType.HUD_CLUTTER]
        )
    else:
        p_type = rng.choice(
            [PerturbationType.SUN_GLARE, PerturbationType.HUD_CLUTTER, PerturbationType.MOTION_HAZE]
        )

    if p_type == PerturbationType.CLEAN:
        return PerturbationConfig(perturbation=PerturbationType.CLEAN)
    if p_type == PerturbationType.SUN_GLARE:
        intensity = 0.20 if difficulty == DifficultyTier.MEDIUM else 0.28
        return PerturbationConfig(
            perturbation=PerturbationType.SUN_GLARE,
            glare_angle_deg=rng.uniform(22.0, 55.0),
            glare_intensity=intensity,
            glare_center_x_norm=rng.uniform(0.25, 0.80),
            glare_center_y_norm=rng.uniform(0.38, 0.78),
            show_ghost_telltales=(difficulty == DifficultyTier.HARD),
        )
    if p_type == PerturbationType.NIGHT_DIM:
        return PerturbationConfig(
            perturbation=PerturbationType.NIGHT_DIM,
            dim_factor=0.68 if difficulty == DifficultyTier.MEDIUM else 0.55,
            noise_sigma=2.5 if difficulty == DifficultyTier.MEDIUM else 4.0,
            show_ghost_telltales=(difficulty == DifficultyTier.HARD),
        )
    if p_type == PerturbationType.HUD_CLUTTER:
        return PerturbationConfig(
            perturbation=PerturbationType.HUD_CLUTTER,
            show_ghost_telltales=True,
            noise_sigma=2.0,
        )
    return PerturbationConfig(
        perturbation=PerturbationType.MOTION_HAZE,
        blur_radius=0.85 if difficulty == DifficultyTier.MEDIUM else 1.15,
        noise_sigma=3.0,
        show_ghost_telltales=True,
    )


def _make_mfd(rng: random.Random) -> MFDTelemetry:
    return MFDTelemetry(
        odometer_km=rng.randint(12400, 185900),
        trip_km=round(rng.uniform(12.4, 849.9), 1),
        outside_temp_c=rng.randint(-5, 42),
        range_km=rng.randint(75, 690),
        tire_psi=rng.randint(29, 38),
        clock_str=f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}",
    )


def _sample_telltales(
    rng: random.Random,
    min_active: int = 1,
    max_active: int = 5,
    required_on: list[TellTaleId] | None = None,
    forbidden: list[TellTaleId] | None = None,
) -> list[TellTaleState]:
    required_set = set(required_on or [])
    forbidden_set = set(forbidden or [])
    candidates = [tid for tid in TellTaleId if tid not in required_set and tid not in forbidden_set]
    target_total = rng.randint(max(min_active, len(required_set)), max(max_active, len(required_set)))
    extra_count = max(0, target_total - len(required_set))
    chosen = required_set | set(rng.sample(candidates, k=min(extra_count, len(candidates))))

    states: list[TellTaleState] = []
    for tid in TellTaleId:
        is_on = tid in chosen
        states.append(
            TellTaleState(
                id=tid,
                color=TELLTALE_DEFAULT_COLORS[tid] if is_on else TellTaleColor.OFF,
                active=is_on,
            )
        )
    return states


def generate_can_state(
    state_id: str,
    seed: int,
    difficulty: DifficultyTier = DifficultyTier.MEDIUM,
    layout: LayoutVariant | None = None,
    theme: ClusterTheme | None = None,
    perturbation: PerturbationType | None = None,
    hide_digital_speed: bool = False,
    injected_fault: FaultType = FaultType.NONE,
    min_active_telltales: int = 2,
    max_active_telltales: int = 6,
    force_red_count: int | None = None,
    force_amber_count: int | None = None,
    force_high_coolant: bool | None = None,
    force_gear: str | None = None,
) -> CANState:
    """Generate a coherent (or intentionally fault-injected) automotive CAN state."""
    rng = random.Random(seed)
    chosen_layout = layout or rng.choice(list(LayoutVariant))
    chosen_theme = theme or rng.choice(list(ClusterTheme))
    perturb_cfg = make_perturbation(rng, difficulty, perturbation)

    # Sample gear & coherent speed/RPM first
    gear = force_gear or rng.choices(["D", "S", "P", "N", "R"], weights=[55, 15, 15, 8, 7])[0]
    if gear in ("P", "N"):
        analog_speed = 0.0
        rpm = rng.choice([750, 800, 850, 900, 1000, 1100])
    elif gear == "R":
        analog_speed = float(rng.choice([5, 10, 15, 20]))
        rpm = rng.choice([1200, 1500, 1800, 2100])
    else:
        analog_speed = float(rng.randrange(20, 195, 5))
        base_rpm = int(1100 + analog_speed * (24 if gear == "D" else 31))
        # Snap RPM near clean readable increments so analog reading tasks stay unambiguous
        rpm = int(min(6200, max(1200, round(base_rpm / 250) * 250)))

    digital_speed = int(round(analog_speed))

    # Coolant temperature: normal operating 82-96°C unless testing thermal rule
    if force_high_coolant is True:
        coolant_temp = round(rng.uniform(118.0, 129.0), 1)
    elif force_high_coolant is False:
        coolant_temp = round(rng.uniform(78.0, 95.0), 1)
    else:
        coolant_temp = round(rng.uniform(80.0, 96.0), 1)

    fuel_pct = round(rng.uniform(18.0, 96.0), 1)
    battery_v = round(rng.uniform(12.6, 14.4), 1)

    # Apply deliberate HMI / safety fault injections
    if injected_fault == FaultType.SPEED_NEEDLE_MISMATCH:
        if gear in ("P", "N"):
            gear = "D"
            analog_speed = float(rng.randrange(45, 155, 5))
            rpm = rng.choice([2250, 2500, 3000, 3500])
        delta = rng.choice([-1, 1]) * rng.randrange(25, 60, 5)
        candidate_digital = int(round(analog_speed + delta))
        if candidate_digital < 5 or candidate_digital > 225:
            candidate_digital = int(round(analog_speed - delta))
        digital_speed = max(0, min(230, candidate_digital))
    elif injected_fault == FaultType.PRNDL_SPEED_CONFLICT:
        gear = rng.choice(["P", "R"])
        analog_speed = float(rng.randrange(45, 130, 5))
        digital_speed = int(round(analog_speed))
        rpm = rng.choice([2500, 3000, 3500, 4000])
    elif injected_fault == FaultType.MISSING_OVERHEAT_TELLTALE:
        coolant_temp = round(rng.uniform(118.0, 129.0), 1)

    # Determine tell-tales respecting thermal & exact count constraints
    required_on: list[TellTaleId] = []
    forbidden: list[TellTaleId] = []
    if coolant_temp >= 115.0:
        if injected_fault == FaultType.MISSING_OVERHEAT_TELLTALE:
            forbidden.append(TellTaleId.COOLANT_TEMP)
        else:
            required_on.append(TellTaleId.COOLANT_TEMP)

    if force_red_count is not None or force_amber_count is not None:
        red_pool = [
            tid for tid, col in TELLTALE_DEFAULT_COLORS.items()
            if col == TellTaleColor.RED and tid not in forbidden
        ]
        amber_pool = [
            tid for tid, col in TELLTALE_DEFAULT_COLORS.items()
            if col == TellTaleColor.AMBER and tid not in forbidden
        ]
        other_pool = [
            tid for tid, col in TELLTALE_DEFAULT_COLORS.items()
            if col in (TellTaleColor.GREEN, TellTaleColor.BLUE) and tid not in forbidden
        ]
        chosen_ids: set[TellTaleId] = set(required_on)
        if force_red_count is not None:
            rem_red = [t for t in red_pool if t not in chosen_ids]
            need_red = max(0, force_red_count - sum(1 for t in chosen_ids if TELLTALE_DEFAULT_COLORS[t] == TellTaleColor.RED))
            chosen_ids.update(rng.sample(rem_red, k=min(need_red, len(rem_red))))
        if force_amber_count is not None:
            rem_amb = [t for t in amber_pool if t not in chosen_ids]
            need_amb = max(0, force_amber_count - sum(1 for t in chosen_ids if TELLTALE_DEFAULT_COLORS[t] == TellTaleColor.AMBER))
            chosen_ids.update(rng.sample(rem_amb, k=min(need_amb, len(rem_amb))))
        # Add 1-3 green/blue indicators as realistic clutter
        chosen_ids.update(rng.sample(other_pool, k=rng.randint(1, len(other_pool))))
        telltales = [
            TellTaleState(
                id=tid,
                color=TELLTALE_DEFAULT_COLORS[tid] if tid in chosen_ids else TellTaleColor.OFF,
                active=(tid in chosen_ids),
            )
            for tid in TellTaleId
        ]
    else:
        telltales = _sample_telltales(
            rng,
            min_active=min_active_telltales,
            max_active=max_active_telltales,
            required_on=required_on,
            forbidden=forbidden,
        )

    return CANState(
        state_id=state_id,
        seed=seed,
        layout=chosen_layout,
        theme=chosen_theme,
        analog_speed_kmh=analog_speed,
        digital_speed_kmh=None if hide_digital_speed else digital_speed,
        hide_digital_speed=hide_digital_speed,
        rpm=rpm,
        gear=gear,
        coolant_temp_c=coolant_temp,
        fuel_pct=fuel_pct,
        battery_v=battery_v,
        telltales=telltales,
        mfd=_make_mfd(rng),
        injected_fault=injected_fault,
        perturbation=perturb_cfg,
    )


def generate_temporal_pair(
    pair_id: str,
    seed: int,
    difficulty: DifficultyTier = DifficultyTier.MEDIUM,
) -> tuple[CANState, CANState, dict[str, str]]:
    """Generate a coherent (T0, T1) state transition pair for comparative reasoning."""
    rng = random.Random(seed)
    layout = rng.choice(list(LayoutVariant))
    theme = rng.choice(list(ClusterTheme))

    t0 = generate_can_state(
        state_id=f"{pair_id}_t0",
        seed=seed,
        difficulty=difficulty,
        layout=layout,
        theme=theme,
        force_gear="D",
        min_active_telltales=2,
        max_active_telltales=4,
    )
    # Keep speed in safe room to move up or down clearly
    t0.analog_speed_kmh = float(rng.randrange(50, 125, 5))
    t0.digital_speed_kmh = int(t0.analog_speed_kmh)
    t0.rpm = int(round((1400 + t0.analog_speed_kmh * 22) / 250) * 250)

    speed_direction = rng.choice(["increased", "decreased", "unchanged"])
    delta = rng.randrange(25, 55, 5)
    if speed_direction == "increased":
        new_speed = min(210.0, t0.analog_speed_kmh + delta)
    elif speed_direction == "decreased":
        new_speed = max(10.0, t0.analog_speed_kmh - delta)
    else:
        new_speed = t0.analog_speed_kmh

    # Pick exactly 1 tell-tale to newly activate between T0 and T1
    inactive_ids = [t.id for t in t0.telltales if not t.active]
    newly_activated = rng.choice(inactive_ids)
    t1_telltales = [
        TellTaleState(
            id=t.id,
            color=TELLTALE_DEFAULT_COLORS[t.id] if (t.active or t.id == newly_activated) else TellTaleColor.OFF,
            active=(t.active or t.id == newly_activated),
        )
        for t in t0.telltales
    ]
    # Note: keep coolant coherent if coolant_temp wasn't newly activated
    if newly_activated == TellTaleId.COOLANT_TEMP:
        new_coolant = round(rng.uniform(118.0, 126.0), 1)
    else:
        new_coolant = t0.coolant_temp_c

    t1 = CANState(
        state_id=f"{pair_id}_t1",
        seed=seed + 10007,
        layout=layout,
        theme=theme,
        analog_speed_kmh=new_speed,
        digital_speed_kmh=int(round(new_speed)),
        hide_digital_speed=False,
        rpm=int(min(6500, max(900, round((1400 + new_speed * 22) / 250) * 250))),
        gear="D",
        coolant_temp_c=new_coolant,
        fuel_pct=max(5.0, round(t0.fuel_pct - 1.5, 1)),
        battery_v=t0.battery_v,
        telltales=t1_telltales,
        mfd=MFDTelemetry(
            odometer_km=t0.mfd.odometer_km + rng.randint(1, 3),
            trip_km=round(t0.mfd.trip_km + 1.2, 1),
            outside_temp_c=t0.mfd.outside_temp_c,
            range_km=max(10, t0.mfd.range_km - 4),
            tire_psi=t0.mfd.tire_psi,
            clock_str=t0.mfd.clock_str,
        ),
        injected_fault=FaultType.NONE,
        perturbation=make_perturbation(rng, difficulty),
    )
    delta_info = {
        "speed_direction": speed_direction,
        "newly_activated_telltale": newly_activated.value,
    }
    return t0, t1, delta_info
