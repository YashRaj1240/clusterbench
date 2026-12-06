"""Procedural ISO-7000 style automotive tell-tale vector icon renderer."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import ImageDraw, ImageFont

from clusterbench.schema import TellTaleColor, TellTaleId

COLOR_RGB_MAP: dict[TellTaleColor, tuple[int, int, int, int]] = {
    TellTaleColor.RED: (255, 59, 68, 255),
    TellTaleColor.AMBER: (255, 179, 25, 255),
    TellTaleColor.GREEN: (46, 229, 132, 255),
    TellTaleColor.BLUE: (64, 165, 255, 255),
    TellTaleColor.OFF: (72, 82, 98, 42),
}


@lru_cache(maxsize=64)
def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = [
        "arialbd.ttf",
        "DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "arial.ttf",
    ]
    try:
        import matplotlib
        mpl_font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
        if mpl_font.exists():
            candidates.append(str(mpl_font))
    except Exception:
        pass
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_telltale_icon(
    draw: ImageDraw.ImageDraw,
    icon_id: TellTaleId,
    color: TellTaleColor,
    cx: float,
    cy: float,
    size: float,
    glow_draw: ImageDraw.ImageDraw | None = None,
) -> tuple[int, int, int, int]:
    """Draw a crisp ISO-style automotive tell-tale centered at (cx, cy).

    Returns exact bounding box (x1, y1, x2, y2) in the draw canvas coordinates.
    """
    rgba = COLOR_RGB_MAP[color]
    rgb = rgba[:3]
    alpha = rgba[3]
    stroke = max(2, int(round(size * 0.085)))
    half = size * 0.5
    x0, y0 = cx - half, cy - half

    def p(nx: float, ny: float) -> tuple[float, float]:
        return (x0 + nx * size, y0 + ny * size)

    if glow_draw is not None and color != TellTaleColor.OFF:
        glow_pad = size * 0.12
        glow_rgba = (*rgb, 48)
        glow_draw.ellipse(
            [cx - half - glow_pad, cy - half - glow_pad, cx + half + glow_pad, cy + half + glow_pad],
            fill=glow_rgba,
        )

    fill_col = (*rgb, alpha)

    if icon_id == TellTaleId.CHECK_ENGINE:
        # Engine block silhouette + intake + fan/exhaust stubs
        body = [
            p(0.24, 0.36), p(0.68, 0.36), p(0.74, 0.44), p(0.84, 0.44),
            p(0.84, 0.70), p(0.72, 0.70), p(0.66, 0.76), p(0.32, 0.76),
            p(0.24, 0.66),
        ]
        draw.polygon(body, outline=fill_col, width=stroke)
        draw.line([p(0.35, 0.24), p(0.57, 0.24)], fill=fill_col, width=stroke)
        draw.line([p(0.46, 0.24), p(0.46, 0.36)], fill=fill_col, width=stroke)
        draw.line([p(0.14, 0.42), p(0.14, 0.64)], fill=fill_col, width=stroke)
        draw.line([p(0.14, 0.53), p(0.24, 0.53)], fill=fill_col, width=stroke)

    elif icon_id == TellTaleId.ABS:
        # Circle + parentheses + "ABS"
        draw.ellipse([*p(0.22, 0.22), *p(0.78, 0.78)], outline=fill_col, width=stroke)
        draw.arc([*p(0.08, 0.14), *p(0.34, 0.86)], start=115, end=245, fill=fill_col, width=stroke)
        draw.arc([*p(0.66, 0.14), *p(0.92, 0.86)], start=295, end=65, fill=fill_col, width=stroke)
        font = _load_bold_font(max(9, int(round(size * 0.25))))
        draw.text((cx, cy), "ABS", fill=fill_col, font=font, anchor="mm")

    elif icon_id == TellTaleId.PARKING_BRAKE:
        draw.ellipse([*p(0.22, 0.22), *p(0.78, 0.78)], outline=fill_col, width=stroke)
        draw.arc([*p(0.08, 0.14), *p(0.34, 0.86)], start=115, end=245, fill=fill_col, width=stroke)
        draw.arc([*p(0.66, 0.14), *p(0.92, 0.86)], start=295, end=65, fill=fill_col, width=stroke)
        font = _load_bold_font(max(10, int(round(size * 0.36))))
        draw.text((cx, cy), "!", fill=fill_col, font=font, anchor="mm")

    elif icon_id == TellTaleId.AIRBAG:
        # Seated person + inflated circular airbag
        draw.ellipse([*p(0.56, 0.18), *p(0.74, 0.36)], fill=fill_col)
        draw.line([p(0.66, 0.38), p(0.54, 0.68), p(0.26, 0.68)], fill=fill_col, width=stroke + 1)
        draw.line([p(0.58, 0.48), p(0.42, 0.56)], fill=fill_col, width=stroke)
        draw.ellipse([*p(0.20, 0.28), *p(0.48, 0.56)], outline=fill_col, width=stroke)

    elif icon_id == TellTaleId.OIL_PRESSURE:
        # Oil can body, handle, spout, and falling drop
        can = [p(0.24, 0.48), p(0.64, 0.48), p(0.76, 0.38), p(0.84, 0.42), p(0.64, 0.68), p(0.24, 0.68)]
        draw.polygon(can, outline=fill_col, width=stroke)
        draw.arc([*p(0.10, 0.42), *p(0.28, 0.64)], start=90, end=280, fill=fill_col, width=stroke)
        draw.line([p(0.36, 0.38), p(0.50, 0.38)], fill=fill_col, width=stroke)
        draw.line([p(0.43, 0.38), p(0.43, 0.48)], fill=fill_col, width=stroke)
        drop = [p(0.84, 0.54), p(0.89, 0.68), p(0.79, 0.68)]
        draw.polygon(drop, fill=fill_col)

    elif icon_id == TellTaleId.BATTERY:
        # Rectangular battery with top terminals and - / + symbols
        draw.rectangle([*p(0.16, 0.30), *p(0.84, 0.78)], outline=fill_col, width=stroke)
        draw.rectangle([*p(0.26, 0.21), *p(0.38, 0.30)], fill=fill_col)
        draw.rectangle([*p(0.62, 0.21), *p(0.74, 0.30)], fill=fill_col)
        # Minus & Plus
        draw.line([p(0.26, 0.54), p(0.40, 0.54)], fill=fill_col, width=stroke)
        draw.line([p(0.60, 0.54), p(0.74, 0.54)], fill=fill_col, width=stroke)
        draw.line([p(0.67, 0.47), p(0.67, 0.61)], fill=fill_col, width=stroke)

    elif icon_id == TellTaleId.COOLANT_TEMP:
        # Vertical thermometer stem + bulb + horizontal fins + wavy coolant line
        draw.line([p(0.50, 0.16), p(0.50, 0.62)], fill=fill_col, width=stroke)
        draw.ellipse([*p(0.41, 0.57), *p(0.59, 0.75)], fill=fill_col)
        for ny in (0.24, 0.35, 0.46):
            draw.line([p(0.50, ny), p(0.64, ny)], fill=fill_col, width=max(2, stroke - 1))
        # Two wavy lines
        for wy in (0.76, 0.87):
            pts = [p(0.16, wy), p(0.30, wy - 0.04), p(0.50, wy + 0.04), p(0.70, wy - 0.04), p(0.84, wy)]
            draw.line(pts, fill=fill_col, width=max(2, stroke - 1))

    elif icon_id == TellTaleId.TPMS:
        # Open-top U-shaped tire cross-section with tread ribs + "!"
        tire_pts = [p(0.28, 0.26), p(0.20, 0.62), p(0.28, 0.78), p(0.72, 0.78), p(0.80, 0.62), p(0.72, 0.26)]
        draw.line(tire_pts, fill=fill_col, width=stroke)
        for tx in (0.36, 0.50, 0.64):
            draw.line([p(tx, 0.78), p(tx, 0.86)], fill=fill_col, width=max(2, stroke - 1))
        font = _load_bold_font(max(10, int(round(size * 0.36))))
        draw.text((cx, cy - size * 0.03), "!", fill=fill_col, font=font, anchor="mm")

    elif icon_id == TellTaleId.SEATBELT:
        # Head, diagonal strap across torso
        draw.ellipse([*p(0.42, 0.14), *p(0.60, 0.32)], fill=fill_col)
        torso = [p(0.30, 0.42), p(0.70, 0.42), p(0.76, 0.84), p(0.24, 0.84)]
        draw.polygon(torso, outline=fill_col, width=stroke)
        draw.line([p(0.22, 0.34), p(0.78, 0.86)], fill=fill_col, width=stroke + 2)

    elif icon_id == TellTaleId.HIGH_BEAM:
        # D-shaped headlamp on right + 4 horizontal light rays on left
        draw.chord([*p(0.42, 0.24), *p(0.88, 0.76)], start=270, end=90, outline=fill_col, width=stroke)
        draw.line([p(0.65, 0.24), p(0.65, 0.76)], fill=fill_col, width=stroke)
        for ry in (0.31, 0.44, 0.56, 0.69):
            draw.line([p(0.14, ry), p(0.52, ry)], fill=fill_col, width=stroke)

    elif icon_id == TellTaleId.TURN_LEFT:
        arrow = [p(0.12, 0.50), p(0.50, 0.20), p(0.50, 0.37), p(0.86, 0.37), p(0.86, 0.63), p(0.50, 0.63), p(0.50, 0.80)]
        draw.polygon(arrow, fill=fill_col)

    elif icon_id == TellTaleId.TURN_RIGHT:
        arrow = [p(0.88, 0.50), p(0.50, 0.20), p(0.50, 0.37), p(0.14, 0.37), p(0.14, 0.63), p(0.50, 0.63), p(0.50, 0.80)]
        draw.polygon(arrow, fill=fill_col)

    elif icon_id == TellTaleId.ESC:
        # Small car + two S-curved skid marks underneath
        car = [p(0.28, 0.38), p(0.36, 0.22), p(0.64, 0.22), p(0.72, 0.38), p(0.76, 0.50), p(0.24, 0.50)]
        draw.polygon(car, outline=fill_col, width=stroke)
        draw.line([p(0.32, 0.56), p(0.22, 0.68), p(0.36, 0.78), p(0.26, 0.88)], fill=fill_col, width=max(2, stroke - 1))
        draw.line([p(0.68, 0.56), p(0.58, 0.68), p(0.72, 0.78), p(0.62, 0.88)], fill=fill_col, width=max(2, stroke - 1))

    elif icon_id == TellTaleId.LANE_ASSIST:
        # Angled lane boundary lines + centered car icon
        draw.line([p(0.14, 0.84), p(0.32, 0.18)], fill=fill_col, width=stroke)
        draw.line([p(0.86, 0.84), p(0.68, 0.18)], fill=fill_col, width=stroke)
        car = [p(0.36, 0.64), p(0.42, 0.44), p(0.58, 0.44), p(0.64, 0.64), p(0.66, 0.78), p(0.34, 0.78)]
        draw.polygon(car, fill=fill_col)

    return (int(round(x0)), int(round(y0)), int(round(x0 + size)), int(round(y0 + size)))
