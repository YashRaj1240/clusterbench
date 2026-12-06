"""Build the 11-slide ClusterBench hackathon submission deck from the official Innodata template."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

TEMPLATE_PATH = Path(r"C:\Users\91736\Downloads\Innodata _ IDEA SUBMISSION.pptx")
DOCS_DIR = Path(__file__).resolve().parent
ROOT_DIR = DOCS_DIR.parent
ASSETS_DIR = DOCS_DIR / "ppt_assets"
IMAGES_DIR = ROOT_DIR / "outputs" / "demo_run" / "images"
CHARTS_DIR = ROOT_DIR / "outputs" / "demo_run" / "charts"

OUT_PPTX = DOCS_DIR / "ClusterBench_Innodata_Submission.pptx"
DOWNLOADS_PPTX = Path(r"C:\Users\91736\Downloads\ClusterBench_Innodata_Submission.pptx")
PREVIEW_DIR = DOCS_DIR / "ppt_preview"

NAVY = RGBColor(0x0B, 0x15, 0x28)
SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
SLATE_BODY = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BLUE = RGBColor(0x00, 0x66, 0xCC)
CYAN = RGBColor(0x02, 0x84, 0xC7)
CYAN_LIGHT = RGBColor(0x38, 0xBD, 0xF8)
ORANGE = RGBColor(0xE8, 0x6C, 0x00)
EMERALD = RGBColor(0x05, 0x96, 0x69)
EMERALD_TINT = RGBColor(0xEC, 0xFD, 0xF5)
EMERALD_BORDER = RGBColor(0xA7, 0xF3, 0xD0)
RED = RGBColor(0xDC, 0x26, 0x26)
RED_TINT = RGBColor(0xFE, 0xF2, 0xF2)
RED_BORDER = RGBColor(0xFE, 0xCA, 0xCA)
CARD_BG = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
BLUE_TINT = RGBColor(0xEF, 0xF6, 0xFF)
BLUE_BORDER = RGBColor(0xBF, 0xDB, 0xFE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK_CARD = RGBColor(0x0D, 0x14, 0x22)

FONT_FAMILY = "Segoe UI"


def _clear_template_textboxes(slide) -> None:
    """Remove generic placeholder text boxes while preserving the official header picture and footer bar."""
    to_remove = [sh for sh in slide.shapes if sh.has_text_frame]
    for sh in to_remove:
        sp = sh._element
        sp.getparent().remove(sp)


def _add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: RGBColor = CARD_BG,
    border: RGBColor | None = CARD_BORDER,
    border_pt: float = 1.0,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and len(sh.adjustments) > 0:
        sh.adjustments[0] = 0.04
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if border is not None:
        sh.line.color.rgb = border
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def _add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size: float = 10.5,
    bold: bool = False,
    color: RGBColor = SLATE_BODY,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    font_name: str = FONT_FAMILY,
    hyperlink: str | None = None,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    if hyperlink:
        run.hyperlink.address = hyperlink
    return tb


def _add_header(slide, kicker: str, title: str, subtitle: str) -> None:
    _add_textbox(slide, 0.38, 0.61, 4.20, 0.20, kicker.upper(), size=7.8, bold=True, color=ORANGE)
    _add_textbox(slide, 0.38, 0.78, 9.24, 0.32, title, size=16.8, bold=True, color=NAVY)
    _add_textbox(slide, 0.38, 1.09, 9.24, 0.22, subtitle, size=9.6, bold=False, color=MUTED)


def _add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float, center_in_box: bool = True):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / float(ih)
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    px = x + (max_w - w) / 2.0 if center_in_box else x
    py = y + (max_h - h) / 2.0 if center_in_box else y
    return slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def _style_cell(cell, text: str, size: float = 8.8, bold: bool = False, color: RGBColor = SLATE_DARK, fill: RGBColor | None = None, align: PP_ALIGN = PP_ALIGN.LEFT):
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.05)
    cell.margin_bottom = Inches(0.05)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_FAMILY
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


def build_deck() -> Path:
    prs = Presentation(str(TEMPLATE_PATH))

    # =========================================================================
    # SLIDE 1: COVER SLIDE
    # =========================================================================
    s1 = prs.slides[0]
    _clear_template_textboxes(s1)

    _add_rect(s1, 0.36, 3.16, 6.08, 2.22, fill=CARD_BG, border=CARD_BORDER, border_pt=1.0)
    rows_s1 = [
        ("TEAM NAME", "ClusterBench (Solo)", NAVY),
        ("TEAM LEADER", "Yash Raj Choudhary  |  Embedded SW Engineer (TFT Clusters & BCM)", SLATE_DARK),
        ("PROBLEM STATEMENT", "Track 2: Visual Task Factory — Automotive TFT Instrument Cluster & HMI Safety", BLUE),
        ("LIVE & SOURCE", "Live App: clusterbench-305178984079.asia-south1.run.app  |  GitHub: YashRaj1240/clusterbench", EMERALD),
    ]
    for idx, (lbl, val, col) in enumerate(rows_s1):
        ry = 3.25 + idx * 0.52
        _add_textbox(s1, 0.50, ry, 1.55, 0.42, lbl, size=8.5, bold=True, color=ORANGE, valign=MSO_ANCHOR.MIDDLE)
        link = "https://clusterbench-305178984079.asia-south1.run.app" if idx == 3 else None
        _add_textbox(s1, 2.02, ry, 4.30, 0.42, val, size=10.2 if idx < 3 else 8.8, bold=(idx in (0, 2, 3)), color=col, valign=MSO_ANCHOR.MIDDLE, hyperlink=link)

    # Right preview card on Cover
    _add_rect(s1, 6.62, 3.16, 3.04, 2.22, fill=DARK_CARD, border=BLUE, border_pt=1.4)
    _add_picture_fit(s1, IMAGES_DIR / "cb_gauge_digital_discrepancy_002.png", 6.72, 3.24, 2.84, 1.28)
    _add_textbox(s1, 6.72, 4.56, 2.84, 0.26, "30 Verified Tasks  •  100% Visibility Proof", size=8.6, bold=True, color=CYAN_LIGHT, align=PP_ALIGN.CENTER)
    _add_textbox(s1, 6.72, 4.82, 2.84, 0.44, "Gemini Flash-Lite: 83.3% vs 16.7% Blind\nExposes Needle & Ghost Tell-Tale Failures", size=8.0, bold=False, color=WHITE, align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 2: BRIEF ABOUT THE IDEA (Problem & Solution at a Glance)
    # =========================================================================
    s2 = prs.slides[1]
    _clear_template_textboxes(s2)
    _add_header(
        s2,
        "Track 2  •  Visual Task Factory",
        "ClusterBench: Automated Eye-Test Factory for Automotive Dashboards",
        "Generating realistic TFT cockpit challenges with 100% symbolic ground truth & catching real VLM blind spots",
    )

    # Left Card: The Real-World Problem
    _add_rect(s2, 0.38, 1.34, 4.46, 3.98, fill=DARK_CARD, border=RED, border_pt=1.3)
    _add_textbox(s2, 0.54, 1.44, 4.14, 0.28, "THE SAFETY & BENCHMARKING GAP", size=9.5, bold=True, color=CYAN_LIGHT)
    _add_picture_fit(s2, IMAGES_DIR / "cb_safety_rule_compliance_002.png", 0.54, 1.76, 4.14, 1.82)
    _add_rect(s2, 0.54, 3.66, 4.14, 0.62, fill=RGBColor(0x2B, 0x12, 0x1A), border=RED, border_pt=1.0)
    _add_textbox(
        s2, 0.64, 3.71, 3.94, 0.52,
        "REAL FAULT EXAMPLE: Engine temp is 120°C (red zone) under night dimness, yet the red overheat warning icon failed to turn on.",
        size=8.6, bold=True, color=RGBColor(0xFE, 0xCA, 0xCA), valign=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        s2, 0.54, 4.38, 4.14, 0.84,
        "• Manual dashboard photo labeling cannot scale across layouts & sun glare.\n"
        "• Public web benchmarks leak into pretraining and allow text-only guessing.",
        size=8.8, color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    # Right Column: Solution Steps + 3 Headline KPIs
    _add_textbox(s2, 5.04, 1.34, 4.58, 0.28, "HOW CLUSTERBENCH SOLVES IT (ZERO AI IN GROUND TRUTH)", size=9.5, bold=True, color=BLUE)
    steps_s2 = [
        ("1", "Pick Car CAN Telemetry & Bugs FIRST", "Lock speed, RPM, PRNDL, temp, 14 icons & faults before drawing—ground truth is known 100% deterministically.", BLUE_TINT, BLUE_BORDER, BLUE),
        ("2", "Paint 2x Cockpit PNG + Optical Stress", "Render 2560->1280px TFT displays across 3 layouts with sun glare, night dim, ghost icons & camera haze.", CARD_BG, CARD_BORDER, CYAN),
        ("3", "Verify Contrast & Benchmark Frontier VLMs", "Audit ΔL >= 30 & IoU = 0, block OCR shortcuts, then test Gemini multimodal vs. --blind text-only.", EMERALD_TINT, EMERALD_BORDER, EMERALD),
    ]
    for idx, (num, hdr, desc, bg, bd, acc) in enumerate(steps_s2):
        sy = 1.68 + idx * 0.88
        _add_rect(s2, 5.04, sy, 4.58, 0.78, fill=bg, border=bd, border_pt=1.1)
        _add_rect(s2, 5.16, sy + 0.19, 0.40, 0.40, fill=acc, border=None)
        _add_textbox(s2, 5.16, sy + 0.19, 0.40, 0.40, num, size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_textbox(s2, 5.66, sy + 0.08, 3.86, 0.24, hdr, size=10.2, bold=True, color=NAVY)
        _add_textbox(s2, 5.66, sy + 0.32, 3.86, 0.40, desc, size=8.3, color=SLATE_BODY)

    # Bottom 3 KPI Cards on Slide 2
    kpis_s2 = [
        ("30 / 30", "Visibility Verified\n(min ΔL = 49.77, IoU = 0)", EMERALD, EMERALD_TINT, EMERALD_BORDER),
        ("100.0%", "Symbolic Oracle\n(Zero VLM GT Bias)", BLUE, BLUE_TINT, BLUE_BORDER),
        ("+66.6%", "Visual Gain vs Blind\n(83.3% vs 16.7% Gemini)", ORANGE, RGBColor(0xFF, 0xF7, 0xED), RGBColor(0xFD, 0xBA, 0x74)),
    ]
    for idx, (big, sub, col, bg, bd) in enumerate(kpis_s2):
        kx = 5.04 + idx * 1.56
        _add_rect(s2, kx, 4.38, 1.46, 0.94, fill=bg, border=bd, border_pt=1.2)
        _add_textbox(s2, kx + 0.06, 4.44, 1.34, 0.40, big, size=16.5, bold=True, color=col, align=PP_ALIGN.CENTER)
        _add_textbox(s2, kx + 0.06, 4.86, 1.34, 0.42, sub, size=7.6, bold=True, color=SLATE_DARK, align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 3: OPPORTUNITY, DIFFERENTIATION & USP
    # =========================================================================
    s3 = prs.slides[2]
    _clear_template_textboxes(s3)
    _add_header(
        s3,
        "Opportunity & Competitive Advantage",
        "Eliminating Circular AI Bias & Exposing Hidden Multimodal Blind Spots",
        "Why deterministic automotive telemetry + programmatic visibility checks outperform manual & VLM-labeled datasets",
    )

    tbl_shape = s3.shapes.add_table(5, 4, Inches(0.38), Inches(1.34), Inches(5.16), Inches(2.96))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.18)
    tbl.columns[1].width = Inches(1.25)
    tbl.columns[2].width = Inches(1.25)
    tbl.columns[3].width = Inches(1.48)

    headers_s3 = ["Dimension", "Manual / Web", "VLM-Labeled", "ClusterBench (Ours)"]
    for ci, htxt in enumerate(headers_s3):
        _style_cell(tbl.cell(0, ci), htxt, size=8.6, bold=True, color=WHITE, fill=(EMERALD if ci == 3 else NAVY), align=PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT)

    rows_s3 = [
        ("Answer Key", "Slow human work", "AI guesses -> biased", "Symbolic CAN State (0 AI)"),
        ("Leakage Guard", "Public web overlap", "Guessable from text", "--blind drops to 16.7%"),
        ("Image Fairness", "Unchecked glare", "Diffusion artifacts", "Pixel ΔL >= 30 & IoU = 0"),
        ("Anti-Shortcut", "OCR cheats needles", "Fixed pixel layout", "Digital hidden + 3 layouts"),
    ]
    for ri, (d, m, v, o) in enumerate(rows_s3, start=1):
        bg = CARD_BG if ri % 2 == 1 else WHITE
        _style_cell(tbl.cell(ri, 0), d, size=8.4, bold=True, color=NAVY, fill=bg)
        _style_cell(tbl.cell(ri, 1), m, size=8.0, color=SLATE_BODY, fill=bg)
        _style_cell(tbl.cell(ri, 2), v, size=8.0, color=RED, fill=bg)
        _style_cell(tbl.cell(ri, 3), o, size=8.1, bold=True, color=EMERALD, fill=EMERALD_TINT)

    # Bottom USP box on Slide 3
    _add_rect(s3, 0.38, 4.44, 5.16, 0.88, fill=BLUE_TINT, border=BLUE, border_pt=1.2)
    _add_textbox(s3, 0.52, 4.50, 4.88, 0.22, "UNIQUE DOMAIN USP (MARELLI TFT CLUSTER ENGINEERING)", size=8.5, bold=True, color=BLUE)
    _add_textbox(
        s3, 0.52, 4.74, 4.88, 0.52,
        "Built from real automotive HIL display failure modes (speed mismatch, unflagged overheat, PRNDL conflict, backlit ghost bleed)—exposing exact model weaknesses.",
        size=8.4, color=NAVY,
    )

    # Right Failure Spotlight Card
    _add_rect(s3, 5.72, 1.34, 3.90, 3.98, fill=DARK_CARD, border=CYAN, border_pt=1.2)
    _add_picture_fit(s3, ASSETS_DIR / "hmi_failure_spotlight.png", 5.78, 1.40, 3.78, 3.86)

    # =========================================================================
    # SLIDE 4: LIST OF FEATURES & 5 ORTHOGONAL VISUAL TASK FAMILIES
    # =========================================================================
    s4 = prs.slides[3]
    _clear_template_textboxes(s4)
    _add_header(
        s4,
        "Core Capabilities & Visual Diversity",
        "5 Orthogonal Visual Task Families Across 3 Cockpit Layouts",
        "Every generated task tests a distinct visual skill using real rendered thumbnails, 14 ISO-7000 icons & 5 optical conditions",
    )

    cards_s4 = [
        (0.38, 1.36, 2.98, 1.90, IMAGES_DIR / "cb_analog_needle_reading_001.png",
         "1. Analog Needle Reading", "Digital speed masked (DRIVE MODE) to force dial angle reading.", BLUE),
        (3.51, 1.36, 2.98, 1.90, IMAGES_DIR / "cb_telltale_color_counting_003.png",
         "2. Tell-Tale Color Counting", "14 ISO icons + faint unlit ghost outlines & HUD clutter.", ORANGE),
        (6.64, 1.36, 2.98, 1.90, IMAGES_DIR / "cb_gauge_digital_discrepancy_002.png",
         "3. Gauge vs. Digital Mismatch", "Catches injected HMI bugs (150 km/h needle vs 190 digital).", RED),
        (0.38, 3.38, 4.52, 1.96, IMAGES_DIR / "cb_safety_rule_compliance_002.png",
         "4. Multi-Signal Safety Compliance", "Cross-checks temp bar (>=115°C), red overheat icon, PRNDL & speed.", EMERALD),
    ]
    for cx, cy, cw, ch, im_path, title, desc, acc in cards_s4:
        _add_rect(s4, cx, cy, cw, ch, fill=DARK_CARD, border=acc, border_pt=1.3)
        img_max_h = 1.14 if cw < 3.5 else 1.24
        _add_picture_fit(s4, im_path, cx + 0.08, cy + 0.08, cw - 0.16, img_max_h)
        ty = cy + img_max_h + 0.12
        _add_textbox(s4, cx + 0.10, ty, cw - 0.20, 0.24, title, size=9.6, bold=True, color=WHITE)
        _add_textbox(s4, cx + 0.10, ty + 0.23, cw - 0.20, 0.36, desc, size=7.9, color=RGBColor(0xCB, 0xD5, 0xE1))

    # Card 5: Side-by-side T0 vs T1 frames for full visual symmetry
    _add_rect(s4, 5.10, 3.38, 4.52, 1.96, fill=DARK_CARD, border=CYAN, border_pt=1.3)
    _add_picture_fit(s4, IMAGES_DIR / "cb_temporal_state_delta_001_t0.png", 5.18, 3.48, 2.02, 1.05)
    _add_picture_fit(s4, IMAGES_DIR / "cb_temporal_state_delta_001_t1.png", 7.52, 3.48, 2.02, 1.05)
    _add_rect(s4, 7.21, 3.84, 0.30, 0.26, fill=ORANGE, border=None)
    _add_textbox(s4, 7.21, 3.84, 0.30, 0.26, "->", size=9.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    _add_textbox(s4, 5.20, 4.74, 4.32, 0.24, "5. Two-Frame Temporal Delta (T0 -> T1)", size=9.6, bold=True, color=WHITE)
    _add_textbox(s4, 5.20, 4.97, 4.32, 0.36, "Compares side-by-side T0 vs T1 frames for speed change & newly lit warnings.", size=7.9, color=RGBColor(0xCB, 0xD5, 0xE1))

    # =========================================================================
    # SLIDE 5: PROCESS FLOW DIAGRAM
    # =========================================================================
    s5 = prs.slides[4]
    _clear_template_textboxes(s5)
    _add_header(
        s5,
        "End-to-End Pipeline",
        "Automated Task Generation, Visibility Gate & VLM Evaluation Flow",
        "Tracing a live fault example from CAN telemetry -> 2x rendering -> pixel verification -> model error taxonomy",
    )
    _add_picture_fit(s5, ASSETS_DIR / "process_flow_ppt.png", 0.34, 1.26, 9.32, 4.08)

    # =========================================================================
    # SLIDE 6: LIVE PROTOTYPE & WEB DASHBOARD SHOWCASE
    # =========================================================================
    s6 = prs.slides[5]
    _clear_template_textboxes(s6)
    _add_header(
        s6,
        "Live Prototype & User Interface",
        "Interactive Google Cloud Run Studio & Task Verification Explorer",
        "Live HTTPS web app + REST API + CLI (clusterbench demo) for inspecting results & generating fresh clusters on demand",
    )

    _add_rect(s6, 0.38, 1.34, 4.50, 3.44, fill=DARK_CARD, border=BLUE, border_pt=1.4)
    _add_textbox(s6, 0.50, 1.41, 4.26, 0.22, "BENCHMARK OVERVIEW & LIVE GENERATOR STUDIO (/)", size=8.4, bold=True, color=CYAN_LIGHT)
    _add_picture_fit(s6, ASSETS_DIR / "live_app_overview.png", 0.46, 1.66, 4.34, 2.74)
    _add_textbox(s6, 0.50, 4.44, 4.26, 0.28, "KPI scorecards, family charts & live POST /api/generate-sample synthesis", size=7.8, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER)

    _add_rect(s6, 5.12, 1.34, 4.50, 3.44, fill=DARK_CARD, border=EMERALD, border_pt=1.4)
    _add_textbox(s6, 5.24, 1.41, 4.26, 0.22, "STANDALONE TASK INSPECTOR & ERROR TAXONOMY (/dashboard.html)", size=8.4, bold=True, color=RGBColor(0x34, 0xD3, 0x99))
    _add_picture_fit(s6, ASSETS_DIR / "live_app_dashboard.png", 5.20, 1.66, 4.34, 2.74)
    _add_textbox(s6, 5.24, 4.44, 4.26, 0.28, "Filterable by task family/difficulty, zoomable PNGs & per-model error pills", size=7.8, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER)

    _add_rect(s6, 0.38, 4.88, 9.24, 0.44, fill=BLUE_TINT, border=BLUE_BORDER, border_pt=1.0)
    _add_textbox(
        s6, 0.50, 4.91, 9.00, 0.38,
        "Live URL: https://clusterbench-305178984079.asia-south1.run.app   |   Swagger Docs: /docs   |   CLI: clusterbench demo --out outputs/demo_run",
        size=8.7, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
        hyperlink="https://clusterbench-305178984079.asia-south1.run.app",
    )

    # =========================================================================
    # SLIDE 7: ARCHITECTURE DIAGRAM
    # =========================================================================
    s7 = prs.slides[6]
    _clear_template_textboxes(s7)
    _add_header(
        s7,
        "System Architecture",
        "Modular Python Pipeline: Telemetry, Vector Optics, Verification & Serving",
        "Clean separation between deterministic generation/validation and pluggable multimodal model evaluators",
    )
    _add_picture_fit(s7, ASSETS_DIR / "architecture_ppt.png", 0.34, 1.26, 9.32, 4.08)

    # =========================================================================
    # SLIDE 8: TECHNOLOGIES USED & EMPIRICAL MODEL EVALUATION RESULTS
    # =========================================================================
    s8 = prs.slides[7]
    _clear_template_textboxes(s8)
    _add_header(
        s8,
        "Tech Stack & Model Findings",
        "Technologies Used & Live Gemini Evaluation Results (N = 30 Tasks)",
        "Exposing clear model strengths (100% digital/rules) vs. weaknesses (50%–66.7% needles & ghost tell-tales)",
    )

    tech_cards = [
        ("Core & Telemetry", "Python 3.12, Pydantic v2, NumPy", BLUE, BLUE_TINT),
        ("2x Rendering & Charts", "Pillow (LANCZOS), Vector ISO Icons, Matplotlib", CYAN, CARD_BG),
        ("Frontier VLMs Tested", "Gemini 3.5 Flash-Lite, 3.1 Flash-Lite-Preview, 3.5 Flash (REST)", ORANGE, RGBColor(0xFF, 0xF7, 0xED)),
        ("Cloud, Web & QA", "FastAPI, Uvicorn, Docker, Google Cloud Run, Pytest (10/10)", EMERALD, EMERALD_TINT),
    ]
    for idx, (t_hdr, t_val, acc, bg) in enumerate(tech_cards):
        ty = 1.32 + idx * 0.72
        _add_rect(s8, 0.38, ty, 3.68, 0.63, fill=bg, border=CARD_BORDER, border_pt=1.0)
        _add_textbox(s8, 0.50, ty + 0.06, 3.44, 0.22, t_hdr, size=8.8, bold=True, color=acc)
        _add_textbox(s8, 0.50, ty + 0.28, 3.44, 0.30, t_val, size=8.0, color=NAVY)

    _add_rect(s8, 0.38, 4.22, 3.68, 1.10, fill=DARK_CARD, border=CYAN, border_pt=1.2)
    _add_textbox(s8, 0.50, 4.28, 3.44, 0.22, "KEY EMPIRICAL FINDINGS", size=8.5, bold=True, color=CYAN_LIGHT)
    _add_textbox(
        s8, 0.50, 4.50, 3.44, 0.78,
        "• +66.6% Blind Gap: 83.3% vs 16.7% proves zero text leakage.\n"
        "• Strength: 100% on mismatch, safety rules & T0->T1.\n"
        "• Weakness: 50%–66.7% on needles & ghost tell-tales.",
        size=8.0, color=WHITE,
    )

    _add_rect(s8, 4.22, 1.32, 5.40, 4.00, fill=DARK_CARD, border=BLUE, border_pt=1.2)
    _add_picture_fit(s8, CHARTS_DIR / "accuracy_by_family.png", 4.30, 1.42, 5.24, 3.25)
    _add_textbox(
        s8, 4.34, 4.74, 5.16, 0.50,
        "Reference check: Gemini-3.5-Flash scored 18/19 (94.7%) before hitting the free-tier 20-RPD cap (6/6 needles & counting; 1 false-alarm discrepancy).",
        size=7.9, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 9: ESTIMATED IMPLEMENTATION COST & SCALABILITY
    # =========================================================================
    s9 = prs.slides[8]
    _clear_template_textboxes(s9)
    _add_header(
        s9,
        "Economics & Performance",
        "Zero-Cost Synthetic Generation & Serverless Evaluation Scaling",
        "Deterministic CPU synthesis eliminates image-generation API fees while Cloud Run scales cleanly to zero",
    )

    econ_kpis = [
        ("$0.00", "Image + GT Generation Cost", "100% local Python CPU synthesis — generate 1,000+ tasks free", EMERALD, EMERALD_TINT, EMERALD_BORDER),
        ("~0.30 s", "Per Verified Cluster Frame", "2x LANCZOS render + pixel contrast & IoU audit per image", BLUE, BLUE_TINT, BLUE_BORDER),
        ("Scale-to-0", "Cloud Run Hosting Cost", "1 vCPU / 1 GiB container; min-instances=0 -> $0 idle spend", ORANGE, RGBColor(0xFF, 0xF7, 0xED), RGBColor(0xFD, 0xBA, 0x74)),
    ]
    for idx, (val, ttl, sub, col, bg, bd) in enumerate(econ_kpis):
        kx = 0.38 + idx * 3.12
        _add_rect(s9, kx, 1.34, 2.98, 1.02, fill=bg, border=bd, border_pt=1.2)
        _add_textbox(s9, kx + 0.12, 1.40, 2.74, 0.38, val, size=17.5, bold=True, color=col)
        _add_textbox(s9, kx + 0.12, 1.78, 2.74, 0.22, ttl, size=9.2, bold=True, color=NAVY)
        _add_textbox(s9, kx + 0.12, 2.00, 2.74, 0.32, sub, size=7.7, color=SLATE_BODY)

    tbl_s9 = s9.shapes.add_table(5, 3, Inches(0.38), Inches(2.50), Inches(4.56), Inches(2.80)).table
    tbl_s9.columns[0].width = Inches(1.75)
    tbl_s9.columns[1].width = Inches(1.50)
    tbl_s9.columns[2].width = Inches(1.31)
    for ci, htxt in enumerate(["Pipeline Stage", "Tooling / Tier", "Observed Cost"]):
        _style_cell(tbl_s9.cell(0, ci), htxt, size=8.4, bold=True, color=WHITE, fill=NAVY)
    cost_rows = [
        ("Image & GT Synthesis", "Python + Pillow (CPU)", "$0.00 (Free)"),
        ("Visibility & Oracle Audit", "NumPy + Pytest", "$0.00 (Free)"),
        ("Frontier Model Evals", "Gemini Flash-Lite (Free Tier)", "$0.00 (Credit/Free)"),
        ("Live Cloud Hosting", "Cloud Run (min-instances=0)", "Free Tier Eligible"),
    ]
    for ri, (st, tl, cs) in enumerate(cost_rows, start=1):
        bg = CARD_BG if ri % 2 == 1 else WHITE
        _style_cell(tbl_s9.cell(ri, 0), st, size=8.2, bold=True, color=NAVY, fill=bg)
        _style_cell(tbl_s9.cell(ri, 1), tl, size=7.9, color=SLATE_BODY, fill=bg)
        _style_cell(tbl_s9.cell(ri, 2), cs, size=8.1, bold=True, color=EMERALD, fill=EMERALD_TINT)

    _add_rect(s9, 5.10, 2.50, 4.52, 2.80, fill=WHITE, border=CARD_BORDER, border_pt=1.1)
    _add_picture_fit(s9, ASSETS_DIR / "cost_scale_chart.png", 5.16, 2.56, 4.40, 2.68)

    # =========================================================================
    # SLIDE 10: DELIVERABLES & VALIDATION EVIDENCE
    # =========================================================================
    s10 = prs.slides[9]
    _clear_template_textboxes(s10)
    _add_header(
        s10,
        "Submission Deliverables & Verification",
        "Complete Hackathon Package — Verified, Reproducible & Live",
        "Every Innodata requirement delivered with automated tests, validation logs, degradation curves & live demo",
    )

    delivs = [
        ("1. Public Source Repository", "github.com/YashRaj1240/clusterbench  •  10/10 pytest passing, zero secrets", "VERIFIED"),
        ("2. 30 Verified Visual Task Packages", "100% visibility pass (min ΔL = 49.77, max IoU = 0.0) across 5 families", "30 / 30"),
        ("3. Independent & Blind Evidence", "100% Symbolic Oracle vs 83.3% Gemini vs 16.7%–26.7% Blind ablation", "PROVEN"),
        ("4. Docs & API Specification", "README.md, TECHNICAL_REPORT.md, DEMO_SCRIPT.md & Swagger /docs", "READY"),
        ("5. Live Cloud Run Prototype", "clusterbench-305178984079.asia-south1.run.app (HTTP 200 across routes)", "LIVE"),
    ]
    for idx, (d_ttl, d_desc, badge) in enumerate(delivs):
        dy = 1.32 + idx * 0.80
        _add_rect(s10, 0.38, dy, 4.72, 0.70, fill=CARD_BG, border=CARD_BORDER, border_pt=1.0)
        _add_rect(s10, 4.24, dy + 0.18, 0.76, 0.34, fill=EMERALD, border=None)
        _add_textbox(s10, 4.24, dy + 0.18, 0.76, 0.34, badge, size=8.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_textbox(s10, 0.50, dy + 0.07, 3.68, 0.24, d_ttl, size=9.2, bold=True, color=NAVY)
        _add_textbox(s10, 0.50, dy + 0.32, 3.68, 0.34, d_desc, size=7.7, color=SLATE_BODY)

    _add_rect(s10, 5.26, 1.32, 4.36, 3.92, fill=DARK_CARD, border=BLUE, border_pt=1.2)
    _add_textbox(s10, 5.38, 1.40, 4.12, 0.24, "OPTICAL & DIFFICULTY DEGRADATION EVIDENCE", size=8.6, bold=True, color=CYAN_LIGHT)
    _add_picture_fit(s10, CHARTS_DIR / "degradation_curves.png", 5.34, 1.70, 4.20, 2.38)
    _add_rect(s10, 5.38, 4.20, 4.12, 0.90, fill=RGBColor(0x13, 0x1E, 0x33), border=BLUE_BORDER, border_pt=0.8)
    _add_textbox(
        s10, 5.48, 4.26, 3.92, 0.78,
        'Reproduce End-to-End Locally:\n'
        'pip install -e ".[dev,web]" && pytest\n'
        'clusterbench demo --out outputs/demo_run',
        size=8.2, bold=True, color=WHITE, font_name="Consolas",
    )

    # =========================================================================
    # SLIDE 11: THANK YOU (Preserve Official Hero + Clean Info Pill)
    # =========================================================================
    s11 = prs.slides[10]
    _add_rect(s11, 0.52, 4.86, 5.65, 0.54, fill=RGBColor(0x0A, 0x10, 0x1D), border=ORANGE, border_pt=1.0)
    _add_textbox(
        s11, 0.64, 4.89, 5.42, 0.48,
        "Yash Raj Choudhary  |  ClusterBench (Track 2: Visual Task Factory)\n"
        "Live: https://clusterbench-305178984079.asia-south1.run.app   •   GitHub: github.com/YashRaj1240/clusterbench",
        size=8.2, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE,
    )

    prs.save(str(OUT_PPTX))
    shutil.copy2(OUT_PPTX, DOWNLOADS_PPTX)
    print("Saved PPTX to:", OUT_PPTX)
    print("Copied PPTX to:", DOWNLOADS_PPTX)
    return OUT_PPTX


def export_previews(pptx_path: Path) -> list[Path]:
    import win32com.client  # type: ignore

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    app = win32com.client.Dispatch("PowerPoint.Application")
    app.Visible = 1
    try:
        pres = app.Presentations.Open(str(pptx_path.resolve()), WithWindow=False)
        out_files: list[Path] = []
        for idx, slide in enumerate(pres.Slides, start=1):
            out_png = PREVIEW_DIR / f"slide_{idx:02d}.png"
            slide.Export(str(out_png.resolve()), "PNG", 1920, 1080)
            out_files.append(out_png)
        pres.Close()
        return out_files
    finally:
        app.Quit()


if __name__ == "__main__":
    out_pptx = build_deck()
    slides = export_previews(out_pptx)
    print(f"Exported {len(slides)} slide PNG previews to {PREVIEW_DIR}")
