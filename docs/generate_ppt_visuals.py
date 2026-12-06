"""Generate high-DPI custom diagrams & visual comparison assets for ClusterBench PPTX."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path(__file__).resolve().parent / "ppt_assets"
IMAGES_DIR = Path(__file__).resolve().parents[1] / "outputs" / "demo_run" / "images"


def _rounded_box(ax, x, y, w, h, fc, ec, lw=2.0, radius=0.02, zorder=2):
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, x1, y1, x2, y2, color="#0284C7", lw=2.4, rad=0.0):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=5,
    )


def make_process_flow() -> Path:
    fig, ax = plt.subplots(figsize=(12.8, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    stages = [
        {
            "x": 0.014,
            "num": "STAGE 1",
            "title": "CAN Telemetry &\nFault Injector",
            "color": "#0A2540",
            "tint": "#EFF6FF",
            "edge": "#2563EB",
            "bullets": [
                "Speed, RPM, PRNDL",
                "Temp °C, 14 Icons",
                "Inject HMI Bugs:",
                "150 vs 190 km/h",
            ],
            "tag": "Answer Key Locked",
        },
        {
            "x": 0.212,
            "num": "STAGE 2",
            "title": "2x Supersampled\nTFT Renderer",
            "color": "#0F4C81",
            "tint": "#F0F9FF",
            "edge": "#0284C7",
            "bullets": [
                "2560 -> 1280 px",
                "3 Cockpit Layouts",
                "Sun Glare & Night",
                "Ghost Icons & Blur",
            ],
            "tag": "Zero Memorization",
        },
        {
            "x": 0.410,
            "num": "STAGE 3",
            "title": "Visibility & Oracle\nValidation Gate",
            "color": "#065F46",
            "tint": "#ECFDF5",
            "edge": "#059669",
            "bullets": [
                "Contrast ΔL >= 30",
                "Overlap IoU = 0.0",
                "Symbolic Oracle GT",
                "Mask Digital Box",
            ],
            "tag": "30/30 Verified",
        },
        {
            "x": 0.608,
            "num": "STAGE 4",
            "title": "VLM + Blind\nEval Harness",
            "color": "#9A3412",
            "tint": "#FFF7ED",
            "edge": "#EA580C",
            "bullets": [
                "Gemini / GPT / Claude",
                "--blind (No Image)",
                "Oracle vs HSV CV",
                "429 Retry + Resume",
            ],
            "tag": "+66.6% Visual Gap",
        },
        {
            "x": 0.806,
            "num": "STAGE 5",
            "title": "Failure Taxonomy\n& Live Studio",
            "color": "#3B0764",
            "tint": "#FAF5FF",
            "edge": "#7C3AED",
            "bullets": [
                "Needle / Icon Errors",
                "Degradation Curves",
                "Live Generator API",
                "Cloud Run Explorer",
            ],
            "tag": "Live Cloud Run",
        },
    ]

    w, h, y0 = 0.178, 0.56, 0.29
    for idx, st in enumerate(stages):
        _rounded_box(ax, st["x"], y0, w, h, fc=st["tint"], ec=st["edge"], lw=2.2, radius=0.022)
        # Header band
        _rounded_box(ax, st["x"] + 0.008, y0 + h - 0.155, w - 0.016, 0.14, fc=st["color"], ec=st["color"], lw=0, radius=0.015, zorder=3)
        ax.text(st["x"] + w / 2, y0 + h - 0.045, st["num"], ha="center", va="center", fontsize=8.2, fontweight="bold", color="#93C5FD", zorder=4)
        ax.text(st["x"] + w / 2, y0 + h - 0.105, st["title"], ha="center", va="center", fontsize=9.4, fontweight="bold", color="#FFFFFF", zorder=4)

        # Bullets
        for bi, b in enumerate(st["bullets"]):
            ax.text(
                st["x"] + 0.014,
                y0 + h - 0.215 - bi * 0.072,
                f"• {b}",
                ha="left",
                va="center",
                fontsize=8.3,
                color="#1E293B",
                fontweight="medium",
                zorder=4,
            )

        # Bottom pill tag
        _rounded_box(ax, st["x"] + 0.010, y0 + 0.022, w - 0.020, 0.072, fc="#FFFFFF", ec=st["edge"], lw=1.2, radius=0.012, zorder=3)
        ax.text(st["x"] + w / 2, y0 + 0.058, st["tag"], ha="center", va="center", fontsize=8.0, fontweight="bold", color=st["color"], zorder=4)

        if idx < len(stages) - 1:
            _arrow(ax, st["x"] + w + 0.002, y0 + h / 2, stages[idx + 1]["x"] - 0.002, y0 + h / 2, color="#0284C7", lw=2.5)

    # Visibility Retry Loop feedback arrow (Stage 3 -> Stage 2)
    _arrow(ax, 0.499, y0 + h + 0.012, 0.301, y0 + h + 0.012, color="#059669", lw=2.2, rad=0.20)
    _rounded_box(ax, 0.280, 0.895, 0.240, 0.070, fc="#ECFDF5", ec="#059669", lw=1.4, radius=0.015, zorder=4)
    ax.text(0.400, 0.930, "Auto Glare Repair Loop (ΔL < 30)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#065F46", zorder=5)

    # Concrete Running Example Strip at Bottom (strictly fits within 0.970 width!)
    _rounded_box(ax, 0.014, 0.035, 0.970, 0.185, fc="#0B1528", ec="#1E3A5F", lw=1.8, radius=0.02)
    ax.text(0.030, 0.165, "CONCRETE EXAMPLE TRACE (Task cb_gauge_digital_discrepancy_002):", ha="left", va="center", fontsize=9.0, fontweight="bold", color="#38BDF8", zorder=4)
    ax.text(
        0.030,
        0.092,
        "1) Inject Analog=150 vs Digital=190 km/h   ->   2) Render Cobalt TFT   ->   3) Gate verifies ΔL >= 49.8, IoU=0.0   ->   4) Gemini passes (YES) vs Blind fail",
        ha="left",
        va="center",
        fontsize=8.3,
        color="#E2E8F0",
        zorder=4,
    )

    out = ASSETS_DIR / "process_flow_ppt.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


def make_architecture_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(12.8, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 4 vertical architectural columns (uniform clean widths)
    cols = [
        (0.014, 0.228, "#EFF6FF", "#2563EB", "1. DATA & TELEMETRY"),
        (0.262, 0.228, "#F0F9FF", "#0284C7", "2. SYNTHESIS & VISION"),
        (0.510, 0.228, "#ECFDF5", "#059669", "3. VERIFY & EVAL GATE"),
        (0.758, 0.228, "#FFF7ED", "#EA580C", "4. SERVING & OUTPUT"),
    ]
    for cx, cw, fc, ec, title in cols:
        _rounded_box(ax, cx, 0.05, cw, 0.90, fc=fc, ec=ec, lw=2.0, radius=0.022, zorder=1)
        _rounded_box(ax, cx + 0.01, 0.855, cw - 0.02, 0.08, fc=ec, ec=ec, lw=0, radius=0.014, zorder=2)
        ax.text(cx + cw / 2, 0.895, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF", zorder=3)

    def mod_box(x, y, w, h, name, desc, ec="#334155"):
        _rounded_box(ax, x, y, w, h, fc="#FFFFFF", ec=ec, lw=1.4, radius=0.014, zorder=3)
        ax.text(x + 0.012, y + h - 0.045, name, ha="left", va="center", fontsize=9.1, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(x + 0.012, y + h * 0.34, desc, ha="left", va="center", fontsize=7.8, color="#475569", zorder=4)

    # Col 1 modules
    mod_box(0.028, 0.62, 0.200, 0.19, "schema.py", "Pydantic v2 contracts:\nCANState, ClusterTask,\nVisibilityProof, ModelPrediction", "#2563EB")
    mod_box(0.028, 0.37, 0.200, 0.21, "can_generator.py", "Coherent vehicle states,\n3 fault injections &\nT0->T1 temporal pairs", "#2563EB")
    mod_box(0.028, 0.10, 0.200, 0.22, "5 Task Families", "Needle, Tell-Tale Count,\nDiscrepancy, Safety Rule,\nTemporal State Delta", "#1E40AF")

    # Col 2 modules
    mod_box(0.276, 0.61, 0.200, 0.20, "telltales.py", "14 procedural ISO-7000\nvector icons + soft glow\n& unlit ghost silhouettes", "#0284C7")
    mod_box(0.276, 0.35, 0.200, 0.22, "renderer.py", "2560x1080 -> 1280x540\nLANCZOS, 3 layouts,\n3 themes, 5 perturbations", "#0284C7")
    mod_box(0.276, 0.10, 0.200, 0.20, "task_factory.py", "Balanced generation,\nglare retry loop, exports\ntasks.jsonl + PNG assets", "#0369A1")

    # Col 3 modules
    mod_box(0.524, 0.61, 0.200, 0.20, "validator.py", "Pixel contrast ΔL >= 30,\nIoU <= 0.01, Symbolic GT,\ndigital-speed masking", "#059669")
    mod_box(0.524, 0.35, 0.200, 0.22, "evaluator.py", "Gemini/OpenAI/Claude\nREST, --blind ablation,\nOracle & HSV heuristic", "#059669")
    mod_box(0.524, 0.10, 0.200, 0.20, "tests/ (Pytest 10/10)", "Unit, visibility, oracle,\nanti-shortcut & FastAPI\nintegration test suite", "#047857")

    # Col 4 modules
    mod_box(0.772, 0.61, 0.200, 0.20, "analytics.py", "Matplotlib charts &\nstandalone HTML\ninspector dashboard", "#EA580C")
    mod_box(0.772, 0.35, 0.200, 0.22, "web.py + FastAPI", "Live Task Studio UI,\nREST /api/generate-sample\n& Swagger /docs", "#EA580C")
    mod_box(0.772, 0.10, 0.200, 0.20, "Cloud Run + CLI", "Docker (asia-south1)\nclusterbench CLI\n(generate/eval/demo)", "#C2410C")

    # Flow arrows across columns
    for y in (0.71, 0.46, 0.20):
        _arrow(ax, 0.240, y, 0.264, y, color="#2563EB", lw=2.2)
        _arrow(ax, 0.488, y, 0.512, y, color="#0284C7", lw=2.2)
        _arrow(ax, 0.736, y, 0.760, y, color="#059669", lw=2.2)

    out = ASSETS_DIR / "architecture_ppt.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


def make_failure_spotlight() -> Path:
    """Create a sleek visual spotlight contrasting 100% Pass vs Real Gemini Failure Modes."""
    fig = plt.figure(figsize=(6.2, 6.2), dpi=260)
    fig.patch.set_facecolor("#0D1422")

    img_pass = Image.open(IMAGES_DIR / "cb_gauge_digital_discrepancy_002.png")
    img_fail = Image.open(IMAGES_DIR / "cb_telltale_color_counting_003.png")

    ax1 = fig.add_axes([0.04, 0.54, 0.92, 0.36])
    ax1.imshow(img_pass)
    ax1.axis("off")

    ax2 = fig.add_axes([0.04, 0.07, 0.92, 0.36])
    ax2.imshow(img_fail)
    ax2.axis("off")

    fig.text(0.04, 0.94, "PASS EXAMPLE: Gauge vs. Digital Mismatch (100% Accuracy)", color="#34D399", fontsize=10.5, fontweight="bold")
    fig.text(0.04, 0.905, "Analog=150 km/h vs Digital=190 km/h  |  Gemini correctly answers: YES", color="#CBD5E1", fontsize=8.5)

    fig.text(0.04, 0.47, "FAILURE EXPOSED: Ghost Tell-Tale Counting (50%–67% Acc)", color="#FB7185", fontsize=10.5, fontweight="bold")
    fig.text(0.04, 0.435, "HUD Clutter + Unlit Ghost Outlines  |  Gemini-3.5-Flash-Lite miscounts red icons (3 vs 4)", color="#CBD5E1", fontsize=8.5)

    out = ASSETS_DIR / "hmi_failure_spotlight.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def make_cost_scale_chart() -> Path:
    """Visual cost comparison showing $0 synthetic generation scaling vs manual/VLM synthesis."""
    fig, ax = plt.subplots(figsize=(6.2, 3.3), dpi=260)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    n_tasks = [30, 100, 300, 500, 1000]
    manual_cost = [n * 2.50 for n in n_tasks]     # ~$2.50/task human annotation estimate
    img_gen_vlm = [n * 0.08 for n in n_tasks]     # ~$0.08/task diffusion + VLM labeling
    clusterbench_gen = [0.0 for _ in n_tasks]     # $0.00 deterministic CPU rendering + symbolic oracle

    ax.plot(n_tasks, manual_cost, marker="o", lw=2.2, color="#DC2626", linestyle="--", label="Manual Creation & Labeling (~$2.50/task)")
    ax.plot(n_tasks, img_gen_vlm, marker="s", lw=2.2, color="#EA580C", linestyle="-.", label="AI Image-Gen + LLM Judge (~$0.08/task)")
    ax.plot(n_tasks, clusterbench_gen, marker="D", lw=3.0, color="#059669", label="ClusterBench Generation + Symbolic GT ($0.00)")

    ax.set_title("Illustrative Generation Cost vs. Dataset Scale", fontsize=10.5, fontweight="bold", color="#0B1528", pad=8)
    ax.set_xlabel("Generated Tasks", fontsize=8.5, color="#334155")
    ax.set_ylabel("Generation Cost (USD)", fontsize=8.5, color="#334155")
    ax.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.tick_params(labelsize=8, colors="#475569")
    ax.legend(fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.tight_layout()
    out = ASSETS_DIR / "cost_scale_chart.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = make_process_flow()
    p2 = make_architecture_diagram()
    p3 = make_failure_spotlight()
    p4 = make_cost_scale_chart()
    print("Generated PPT visuals:", p1, p2, p3, p4)


if __name__ == "__main__":
    main()
