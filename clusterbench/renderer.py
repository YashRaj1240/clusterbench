"""High-DPI 2x supersampled TFT automotive instrument cluster renderer."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from clusterbench.schema import (
    BoundingBox,
    CANState,
    ClusterTheme,
    LayoutVariant,
    PerturbationType,
    TellTaleColor,
    TellTaleId,
)
from clusterbench.telltales import draw_telltale_icon

FINAL_WIDTH = 1280
FINAL_HEIGHT = 540
SCALE = 2  # 2x supersampling -> 2560x1080 downsampled via LANCZOS


THEME_PALETTES: dict[ClusterTheme, dict[str, tuple[int, int, int]]] = {
    ClusterTheme.OEM_COBALT: {
        "bg_outer": (10, 14, 22),
        "bg_panel": (16, 22, 34),
        "bezel": (46, 62, 88),
        "accent": (56, 168, 255),
        "accent_soft": (28, 72, 118),
        "needle": (255, 68, 58),
        "text": (236, 244, 255),
        "muted": (140, 158, 184),
        "redline": (245, 58, 68),
    },
    ClusterTheme.SPORT_CRIMSON: {
        "bg_outer": (12, 10, 14),
        "bg_panel": (22, 16, 22),
        "bezel": (88, 44, 52),
        "accent": (255, 138, 48),
        "accent_soft": (110, 42, 28),
        "needle": (255, 48, 48),
        "text": (250, 240, 236),
        "muted": (175, 148, 146),
        "redline": (255, 45, 65),
    },
    ClusterTheme.ECO_EMERALD: {
        "bg_outer": (8, 16, 16),
        "bg_panel": (14, 26, 26),
        "bezel": (40, 82, 76),
        "accent": (46, 224, 158),
        "accent_soft": (22, 84, 68),
        "needle": (255, 196, 46),
        "text": (234, 250, 244),
        "muted": (138, 174, 164),
        "redline": (248, 64, 72),
    },
}


@lru_cache(maxsize=64)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = (
        [
            "arialbd.ttf",
            "DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "arial.ttf",
        ]
        if bold
        else [
            "arial.ttf",
            "DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "arialbd.ttf",
        ]
    )
    try:
        import matplotlib
        ttf_name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        mpl_font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ttf_name
        if mpl_font.exists():
            candidates.append(str(mpl_font))
    except Exception:
        pass
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _polar(cx: float, cy: float, radius: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return (cx + radius * math.cos(rad), cy + radius * math.sin(rad))


def _draw_radial_gauge(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    value: float,
    min_val: float,
    max_val: float,
    major_step: float,
    minor_per_major: int,
    label: str,
    unit: str,
    palette: dict[str, tuple[int, int, int]],
    redline_start: float | None = None,
    label_divisor: float = 1.0,
) -> BoundingBox:
    """Draw a precision analog dial gauge and return its bounding box in 2x coordinates."""
    start_deg = 135.0
    sweep_deg = 270.0
    end_deg = start_deg + sweep_deg

    # Outer bezel & face
    draw.ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius],
        fill=palette["bg_panel"],
        outline=palette["bezel"],
        width=6,
    )
    inner_r = radius * 0.93
    draw.arc(
        [cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
        start=int(start_deg),
        end=int(end_deg),
        fill=palette["accent_soft"],
        width=10,
    )

    # Progress arc up to current value
    frac = max(0.0, min(1.0, (value - min_val) / (max_val - min_val)))
    val_deg = start_deg + frac * sweep_deg
    if frac > 0.005:
        draw.arc(
            [cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
            start=int(start_deg),
            end=int(round(val_deg)),
            fill=palette["accent"],
            width=10,
        )

    # Optional redline zone arc
    if redline_start is not None and redline_start < max_val:
        red_frac = max(0.0, min(1.0, (redline_start - min_val) / (max_val - min_val)))
        red_deg = start_deg + red_frac * sweep_deg
        draw.arc(
            [cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
            start=int(round(red_deg)),
            end=int(end_deg),
            fill=palette["redline"],
            width=12,
        )

    # Major & minor ticks
    num_majors = int(round((max_val - min_val) / major_step))
    total_minors = num_majors * minor_per_major
    tick_font = _font(max(18, int(radius * 0.105)), bold=True)
    for idx in range(total_minors + 1):
        t_val = min_val + idx * (major_step / minor_per_major)
        t_frac = (t_val - min_val) / (max_val - min_val)
        ang = start_deg + t_frac * sweep_deg
        is_major = idx % minor_per_major == 0
        is_red = redline_start is not None and t_val >= redline_start - 1e-6

        outer_pt = _polar(cx, cy, radius * 0.89, ang)
        inner_pt = _polar(cx, cy, radius * (0.76 if is_major else 0.82), ang)
        tick_col = palette["redline"] if is_red else (palette["text"] if is_major else palette["muted"])
        draw.line([inner_pt, outer_pt], fill=tick_col, width=(5 if is_major else 3))

        if is_major:
            lbl_val = t_val / label_divisor
            lbl_txt = f"{int(round(lbl_val))}" if abs(lbl_val - round(lbl_val)) < 1e-4 else f"{lbl_val:.1f}"
            lbl_pt = _polar(cx, cy, radius * 0.62, ang)
            draw.text(lbl_pt, lbl_txt, fill=tick_col, font=tick_font, anchor="mm")

    # Gauge title & unit
    unit_font = _font(max(16, int(radius * 0.095)), bold=True)
    lbl_font = _font(max(14, int(radius * 0.08)), bold=False)
    draw.text((cx, cy + radius * 0.36), unit, fill=palette["accent"], font=unit_font, anchor="mm")
    draw.text((cx, cy + radius * 0.50), label, fill=palette["muted"], font=lbl_font, anchor="mm")

    # Tapered needle + drop shadow + center cap
    tip = _polar(cx, cy, radius * 0.80, val_deg)
    tail = _polar(cx, cy, -radius * 0.16, val_deg)
    left_base = _polar(cx, cy, radius * 0.055, val_deg - 90.0)
    right_base = _polar(cx, cy, radius * 0.055, val_deg + 90.0)
    draw.polygon([tip, left_base, tail, right_base], fill=palette["needle"])
    # Highlight core line along needle
    draw.line([_polar(cx, cy, radius * 0.06, val_deg), _polar(cx, cy, radius * 0.77, val_deg)], fill=(255, 210, 195), width=3)

    cap_r = radius * 0.085
    draw.ellipse(
        [cx - cap_r, cy - cap_r, cx + cap_r, cy + cap_r],
        fill=(32, 38, 48),
        outline=palette["bezel"],
        width=4,
    )

    return BoundingBox(
        label=label.lower().replace(" ", "_"),
        category="dial_gauge",
        x1=int((cx - radius) / SCALE),
        y1=int((cy - radius) / SCALE),
        x2=int((cx + radius) / SCALE),
        y2=int((cy + radius) / SCALE),
    )


def _draw_coolant_bar(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    coolant_c: float,
    palette: dict[str, tuple[int, int, int]],
) -> BoundingBox:
    """Draw a horizontal precision coolant gauge (60-130°C) with explicit redline >=115°C."""
    draw.rounded_rectangle([x1, y1, x2, y2], radius=12, fill=palette["bg_panel"], outline=palette["bezel"], width=3)
    pad_x = 24
    bar_x1, bar_x2 = x1 + pad_x, x2 - pad_x
    bar_y1, bar_y2 = y1 + 42, y1 + 60
    min_c, max_c = 60.0, 130.0
    red_c = 115.0

    # Background bar track
    draw.rounded_rectangle([bar_x1, bar_y1, bar_x2, bar_y2], radius=6, fill=(32, 40, 52))
    red_x = bar_x1 + (red_c - min_c) / (max_c - min_c) * (bar_x2 - bar_x1)
    draw.rounded_rectangle([red_x, bar_y1, bar_x2, bar_y2], radius=4, fill=(130, 28, 36))

    # Active fill up to current coolant temp
    frac = max(0.0, min(1.0, (coolant_c - min_c) / (max_c - min_c)))
    cur_x = bar_x1 + frac * (bar_x2 - bar_x1)
    fill_col = palette["redline"] if coolant_c >= red_c else palette["accent"]
    draw.rounded_rectangle([bar_x1, bar_y1, max(bar_x1 + 8, cur_x), bar_y2], radius=5, fill=fill_col)

    # Needle pointer marker on bar
    draw.polygon([(cur_x, bar_y1 - 8), (cur_x - 7, bar_y1 - 18), (cur_x + 7, bar_y1 - 18)], fill=(255, 255, 255))

    hdr_font = _font(20, bold=True)
    tick_font = _font(17, bold=True)
    draw.text((bar_x1, y1 + 14), "COOLANT TEMP", fill=palette["muted"], font=hdr_font, anchor="lm")
    draw.text((bar_x2, y1 + 14), f"{int(round(coolant_c))} °C", fill=fill_col, font=hdr_font, anchor="rm")

    for t in (60, 90, 115, 130):
        tx = bar_x1 + (t - min_c) / (max_c - min_c) * (bar_x2 - bar_x1)
        tcol = palette["redline"] if t >= 115 else palette["muted"]
        draw.line([(tx, bar_y2 + 2), (tx, bar_y2 + 10)], fill=tcol, width=3)
        draw.text((tx, bar_y2 + 24), f"{t}", fill=tcol, font=tick_font, anchor="mm")

    return BoundingBox(
        label="coolant_gauge",
        category="coolant_gauge",
        x1=int(x1 / SCALE),
        y1=int(y1 / SCALE),
        x2=int(x2 / SCALE),
        y2=int(y2 / SCALE),
    )


def _draw_fuel_bar(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    fuel_pct: float,
    palette: dict[str, tuple[int, int, int]],
) -> BoundingBox:
    draw.rounded_rectangle([x1, y1, x2, y2], radius=12, fill=palette["bg_panel"], outline=palette["bezel"], width=3)
    pad_x = 24
    bar_x1, bar_x2 = x1 + pad_x, x2 - pad_x
    bar_y1, bar_y2 = y1 + 42, y1 + 58

    draw.rounded_rectangle([bar_x1, bar_y1, bar_x2, bar_y2], radius=6, fill=(32, 40, 52))
    frac = max(0.0, min(1.0, fuel_pct / 100.0))
    fill_col = (255, 179, 25) if fuel_pct <= 15.0 else palette["accent"]
    draw.rounded_rectangle([bar_x1, bar_y1, max(bar_x1 + 8, bar_x1 + frac * (bar_x2 - bar_x1)), bar_y2], radius=5, fill=fill_col)

    hdr_font = _font(20, bold=True)
    tick_font = _font(17, bold=True)
    draw.text((bar_x1, y1 + 14), "FUEL LEVEL", fill=palette["muted"], font=hdr_font, anchor="lm")
    draw.text((bar_x2, y1 + 14), f"{int(round(fuel_pct))}%", fill=palette["text"], font=hdr_font, anchor="rm")
    draw.text((bar_x1, bar_y2 + 22), "E", fill=(255, 179, 25), font=tick_font, anchor="mm")
    draw.text(((bar_x1 + bar_x2) / 2, bar_y2 + 22), "1/2", fill=palette["muted"], font=tick_font, anchor="mm")
    draw.text((bar_x2, bar_y2 + 22), "F", fill=palette["muted"], font=tick_font, anchor="mm")

    return BoundingBox(
        label="fuel_gauge",
        category="fuel_gauge",
        x1=int(x1 / SCALE),
        y1=int(y1 / SCALE),
        x2=int(x2 / SCALE),
        y2=int(y2 / SCALE),
    )


def _draw_digital_and_gear_box(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    state: CANState,
    palette: dict[str, tuple[int, int, int]],
) -> list[BoundingBox]:
    boxes: list[BoundingBox] = []
    draw.rounded_rectangle([x1, y1, x2, y2], radius=16, fill=palette["bg_panel"], outline=palette["bezel"], width=4)
    cx = (x1 + x2) / 2.0

    # Top: Digital speed OR Trip/Odometer placeholder when analog-only task masks digital speed
    if not state.hide_digital_speed and state.digital_speed_kmh is not None:
        spd_font = _font(96, bold=True)
        unit_font = _font(24, bold=True)
        draw.text((cx, y1 + 66), f"{state.digital_speed_kmh}", fill=palette["text"], font=spd_font, anchor="mm")
        draw.text((cx, y1 + 124), "km/h", fill=palette["accent"], font=unit_font, anchor="mm")
        boxes.append(
            BoundingBox(
                label="digital_speed",
                category="digital_speed",
                x1=int((x1 + 12) / SCALE),
                y1=int((y1 + 10) / SCALE),
                x2=int((x2 - 12) / SCALE),
                y2=int((y1 + 140) / SCALE),
            )
        )
    else:
        # Analog-only mode: show active ADAS / Drive mode card instead of digital speed
        title_font = _font(22, bold=True)
        sub_font = _font(32, bold=True)
        draw.text((cx, y1 + 48), "DRIVE MODE", fill=palette["muted"], font=title_font, anchor="mm")
        mode_lbl = "SPORT" if state.gear == "S" else ("PARKED" if state.gear == "P" else "COMFORT")
        draw.text((cx, y1 + 96), mode_lbl, fill=palette["accent"], font=sub_font, anchor="mm")

    # Divider line
    div_y = y1 + 148
    draw.line([(x1 + 24, div_y), (x2 - 24, div_y)], fill=palette["bezel"], width=3)

    # PRNDL Gear Strip
    gears = ["P", "R", "N", "D", "S"]
    g_font = _font(32, bold=True)
    spacing = (x2 - x1 - 48) / len(gears)
    gx_start = x1 + 24 + spacing * 0.5
    gy = div_y + 44
    for idx, g in enumerate(gears):
        gx = gx_start + idx * spacing
        is_active = g == state.gear
        if is_active:
            box_col = palette["redline"] if g in ("P", "R") else palette["accent"]
            draw.rounded_rectangle([gx - 28, gy - 26, gx + 28, gy + 26], radius=10, fill=box_col)
            draw.text((gx, gy), g, fill=(10, 14, 20), font=g_font, anchor="mm")
        else:
            draw.text((gx, gy), g, fill=palette["muted"], font=g_font, anchor="mm")

    boxes.append(
        BoundingBox(
            label="gear_indicator",
            category="gear_indicator",
            x1=int((x1 + 16) / SCALE),
            y1=int((div_y + 12) / SCALE),
            x2=int((x2 - 16) / SCALE),
            y2=int((div_y + 76) / SCALE),
        )
    )

    # Bottom MFD telemetry strip (contains realistic distractor metrics!)
    mfd_y = div_y + 92
    mfd_font = _font(21, bold=False)
    mfd_bold = _font(22, bold=True)
    draw.text((x1 + 24, mfd_y), f"ODO {state.mfd.odometer_km:,} km", fill=palette["muted"], font=mfd_font, anchor="lm")
    draw.text((x2 - 24, mfd_y), f"{state.mfd.outside_temp_c} °C", fill=palette["text"], font=mfd_bold, anchor="rm")
    draw.text((x1 + 24, mfd_y + 34), f"TRIP {state.mfd.trip_km:.1f} km", fill=palette["muted"], font=mfd_font, anchor="lm")
    draw.text((x2 - 24, mfd_y + 34), f"RNG {state.mfd.range_km} km", fill=palette["text"], font=mfd_bold, anchor="rm")

    if state.perturbation.perturbation == PerturbationType.HUD_CLUTTER:
        draw.text((x1 + 24, mfd_y + 68), f"TPMS {state.mfd.tire_psi} PSI", fill=palette["accent"], font=mfd_font, anchor="lm")
        draw.text((x2 - 24, mfd_y + 68), f"{state.battery_v:.1f}V | {state.mfd.clock_str}", fill=palette["muted"], font=mfd_font, anchor="rm")

    return boxes


def _apply_perturbations(img: Image.Image, state: CANState) -> Image.Image:
    """Apply realistic optical / display perturbations in final 1280x540 space."""
    cfg = state.perturbation
    if cfg.perturbation == PerturbationType.CLEAN:
        return img

    arr = np.asarray(img).astype(np.float32)
    h, w, _ = arr.shape

    if cfg.perturbation == PerturbationType.SUN_GLARE and cfg.glare_intensity > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = cfg.glare_center_x_norm * w
        cy = cfg.glare_center_y_norm * h
        ang = math.radians(cfg.glare_angle_deg)
        # Diagonal rotated Gaussian flare band
        dx = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        dy = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
        flare = np.exp(-((dx / (w * 0.42)) ** 2 + (dy / (h * 0.24)) ** 2))
        glare_rgb = np.array([255.0, 246.0, 224.0], dtype=np.float32)
        alpha = np.clip(flare * cfg.glare_intensity, 0.0, 0.45)[..., None]
        arr = arr * (1.0 - alpha) + glare_rgb * alpha

    if cfg.perturbation == PerturbationType.NIGHT_DIM:
        arr = arr * cfg.dim_factor
        # Faint blue/slate ambient backlight lift
        arr[..., 2] = np.clip(arr[..., 2] + 6.0, 0, 255)

    if cfg.noise_sigma > 0:
        rng = np.random.default_rng(state.seed + 99)
        noise = rng.normal(0.0, cfg.noise_sigma, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255)

    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if cfg.blur_radius > 0:
        out = out.filter(ImageFilter.GaussianBlur(radius=cfg.blur_radius))

    return out


def render_cluster(
    state: CANState,
    output_path: str | Path | None = None,
) -> tuple[Image.Image, list[BoundingBox]]:
    """Render a full TFT instrument cluster image + exact final-res bounding boxes."""
    w2, h2 = FINAL_WIDTH * SCALE, FINAL_HEIGHT * SCALE
    palette = THEME_PALETTES[state.theme]
    canvas = Image.new("RGBA", (w2, h2), (*palette["bg_outer"], 255))
    glow_layer = Image.new("RGBA", (w2, h2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    glow_draw = ImageDraw.Draw(glow_layer, "RGBA")

    # Outer cockpit bezel frame
    draw.rounded_rectangle(
        [24, 20, w2 - 24, h2 - 20],
        radius=44,
        fill=(*palette["bg_outer"], 255),
        outline=(*palette["bezel"], 255),
        width=6,
    )
    # Subtle top status bar background
    draw.rounded_rectangle([60, 36, w2 - 60, 128], radius=22, fill=(*palette["bg_panel"], 220))

    boxes: list[BoundingBox] = []

    # Layout-specific dial & MFD placement
    if state.layout == LayoutVariant.DUAL_DIAL_SPORT:
        boxes.append(
            _draw_radial_gauge(
                draw, cx=450, cy=580, radius=370, value=state.analog_speed_kmh,
                min_val=0, max_val=240, major_step=20, minor_per_major=4,
                label="SPEEDOMETER", unit="km/h", palette=palette,
            )
        )
        boxes.append(
            _draw_radial_gauge(
                draw, cx=w2 - 450, cy=580, radius=370, value=state.rpm,
                min_val=0, max_val=8000, major_step=1000, minor_per_major=4,
                label="TACHOMETER", unit="x1000 RPM", palette=palette,
                redline_start=6500, label_divisor=1000.0,
            )
        )
        boxes.extend(_draw_digital_and_gear_box(draw, 910, 175, w2 - 910, 505, state, palette))
        boxes.append(_draw_coolant_bar(draw, 910, 530, w2 - 910, 645, state.coolant_temp_c, palette))
        boxes.append(_draw_fuel_bar(draw, 910, 668, w2 - 910, 775, state.fuel_pct, palette))

    elif state.layout == LayoutVariant.CENTRAL_SPEED_COMPACT:
        # Center dominant speedometer + left tachometer + right MFD/coolant/fuel
        boxes.append(
            _draw_radial_gauge(
                draw, cx=w2 / 2, cy=560, radius=360, value=state.analog_speed_kmh,
                min_val=0, max_val=240, major_step=20, minor_per_major=4,
                label="SPEEDOMETER", unit="km/h", palette=palette,
            )
        )
        boxes.append(
            _draw_radial_gauge(
                draw, cx=420, cy=460, radius=285, value=state.rpm,
                min_val=0, max_val=8000, major_step=1000, minor_per_major=4,
                label="TACHOMETER", unit="x1000 RPM", palette=palette,
                redline_start=6500, label_divisor=1000.0,
            )
        )
        boxes.append(_draw_coolant_bar(draw, 140, 785, 700, 900, state.coolant_temp_c, palette))
        boxes.extend(_draw_digital_and_gear_box(draw, w2 - 790, 185, w2 - 110, 520, state, palette))
        boxes.append(_draw_fuel_bar(draw, w2 - 790, 548, w2 - 110, 660, state.fuel_pct, palette))

    else:  # HYBRID_COCKPIT: Left Tach, Right Speedo (swapped!), Center telemetry
        boxes.append(
            _draw_radial_gauge(
                draw, cx=450, cy=580, radius=370, value=state.rpm,
                min_val=0, max_val=8000, major_step=1000, minor_per_major=4,
                label="TACHOMETER", unit="x1000 RPM", palette=palette,
                redline_start=6500, label_divisor=1000.0,
            )
        )
        boxes.append(
            _draw_radial_gauge(
                draw, cx=w2 - 450, cy=580, radius=370, value=state.analog_speed_kmh,
                min_val=0, max_val=240, major_step=20, minor_per_major=4,
                label="SPEEDOMETER", unit="km/h", palette=palette,
            )
        )
        boxes.extend(_draw_digital_and_gear_box(draw, 910, 175, w2 - 910, 505, state, palette))
        boxes.append(_draw_coolant_bar(draw, 910, 530, w2 - 910, 645, state.coolant_temp_c, palette))
        boxes.append(_draw_fuel_bar(draw, 910, 668, w2 - 910, 775, state.fuel_pct, palette))

    # Draw Tell-Tales in dedicated header strip (all 14 slots evenly spaced so zero overlap!)
    # Active ones always draw; inactive ones draw faintly only when show_ghost_telltales=True
    slot_x_start = 150
    slot_x_end = w2 - 150
    n_slots = len(state.telltales)
    slot_step = (slot_x_end - slot_x_start) / max(1, n_slots - 1)
    icon_size = 78.0
    icon_cy = 82.0

    for idx, tt in enumerate(state.telltales):
        icx = slot_x_start + idx * slot_step
        if not tt.active and not state.perturbation.show_ghost_telltales:
            continue
        col = tt.color if tt.active else TellTaleColor.OFF
        x1, y1, x2, y2 = draw_telltale_icon(
            draw=draw,
            icon_id=tt.id,
            color=col,
            cx=icx,
            cy=icon_cy,
            size=icon_size,
            glow_draw=glow_draw if tt.active else None,
        )
        if tt.active:
            boxes.append(
                BoundingBox(
                    label=tt.id.value,
                    category=f"telltale_{tt.color.value}",
                    x1=int(x1 / SCALE),
                    y1=int(y1 / SCALE),
                    x2=int(x2 / SCALE),
                    y2=int(y2 / SCALE),
                )
            )

    # Extra HUD clutter pill card when HUD_CLUTTER is active (layout-aware so zero dial overlap)
    if state.perturbation.perturbation == PerturbationType.HUD_CLUTTER:
        if state.layout == LayoutVariant.CENTRAL_SPEED_COMPACT:
            hud_x1, hud_y1, hud_x2, hud_y2 = w2 - 790, 690, w2 - 110, 815
        else:
            hud_x1, hud_y1, hud_x2, hud_y2 = 910, 815, w2 - 910, 935
        hud_cx = (hud_x1 + hud_x2) / 2.0
        draw.rounded_rectangle([hud_x1, hud_y1, hud_x2, hud_y2], radius=14, fill=(24, 34, 50, 240), outline=palette["accent"], width=3)
        nav_font = _font(22, bold=True)
        sub_font = _font(19, bold=False)
        draw.text((hud_cx, hud_y1 + 38), "NAV: TURN RIGHT IN 350 m", fill=palette["text"], font=nav_font, anchor="mm")
        draw.text((hud_cx, hud_y1 + 78), "MEDIA: FM 104.8 MHz  |  VOL 18", fill=palette["muted"], font=sub_font, anchor="mm")

    # Crop glow strictly to top tell-tale strip (y: 0..170 at 2x) for ~10x faster blur & composite,
    # and convert canvas to RGB before LANCZOS downsampling (avoids RGBA alpha-premultiply overhead).
    canvas_1x = canvas.convert("RGB").resize((FINAL_WIDTH, FINAL_HEIGHT), resample=Image.Resampling.LANCZOS)
    strip_h_2x = 170
    strip_h_1x = strip_h_2x // SCALE
    glow_strip = (
        glow_layer.crop((0, 0, w2, strip_h_2x))
        .resize((FINAL_WIDTH, strip_h_1x), resample=Image.Resampling.BILINEAR)
        .filter(ImageFilter.GaussianBlur(radius=5))
    )
    top_rgb = Image.alpha_composite(
        canvas_1x.crop((0, 0, FINAL_WIDTH, strip_h_1x)).convert("RGBA"),
        glow_strip,
    ).convert("RGB")
    canvas_1x.paste(top_rgb, (0, 0))
    final_img = _apply_perturbations(canvas_1x, state)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        final_img.save(out, format="PNG")

    return final_img, boxes


def render_temporal_composite(
    img_t0: Image.Image,
    img_t1: Image.Image,
    output_path: str | Path | None = None,
) -> Image.Image:
    """Create a crisp stacked/side-by-side T0 vs T1 image with explicit frame headers."""
    # Stacked vertically preserves full 1280px horizontal resolution for sharp needle/icon reading!
    header_h = 40
    gap = 16
    w = FINAL_WIDTH
    h = header_h * 2 + FINAL_HEIGHT * 2 + gap
    comp = Image.new("RGB", (w, h), (14, 18, 26))
    draw = ImageDraw.Draw(comp)
    hdr_font = _font(22, bold=True)

    draw.rectangle([0, 0, w, header_h], fill=(24, 34, 52))
    draw.text((24, header_h // 2), "FRAME T0  (t = 0.0 s) — BASELINE SNAPSHOT", fill=(96, 200, 255), font=hdr_font, anchor="lm")
    comp.paste(img_t0, (0, header_h))

    y_t1_hdr = header_h + FINAL_HEIGHT + gap
    draw.rectangle([0, y_t1_hdr, w, y_t1_hdr + header_h], fill=(24, 34, 52))
    draw.text((24, y_t1_hdr + header_h // 2), "FRAME T1  (t = 2.0 s) — SUBSEQUENT SNAPSHOT", fill=(255, 190, 80), font=hdr_font, anchor="lm")
    comp.paste(img_t1, (0, y_t1_hdr + header_h))

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        comp.save(out, format="PNG")
    return comp
