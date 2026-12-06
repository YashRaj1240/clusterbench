# ClusterBench — Automotive TFT Instrument Cluster & HMI Safety Visual Task Factory

**Innodata AI Hackathon — Track 2: Visual Task Factory**

- **Live Web Application (Google Cloud Run, `asia-south1`):** https://clusterbench-305178984079.asia-south1.run.app
- **Interactive API Docs (Swagger):** https://clusterbench-305178984079.asia-south1.run.app/docs
- **Standalone Evaluation Explorer:** https://clusterbench-305178984079.asia-south1.run.app/dashboard.html
- **Health Check:** https://clusterbench-305178984079.asia-south1.run.app/health

`ClusterBench` is an automated synthetic visual evaluation pipeline that generates high-DPI automotive TFT digital/analog instrument cluster tasks, derives **100% deterministic symbolic ground-truth answers** directly from underlying CAN-bus telemetry (without any VLM in the ground-truth loop), proves visual evidence legibility via programmatic contrast and bounding-box checks, and benchmarks multimodal AI models across realistic cockpit perturbations.

---

## Why This Problem Matters

Modern automotive cockpits rely on software-driven **TFT Instrument Clusters** displaying safety-critical driver information: speed, RPM, PRNDL gear states, coolant temperature thresholds, and ISO-7000 warning tell-tales. During automated optical Hardware-in-the-Loop (HIL) inspection, HMI verification, and driver-assistance scene understanding, misreading an analog needle, missing an active red warning tell-tale under windshield sun glare, or failing to flag a contradictory gauge-vs-digital readout is a **safety-critical failure**.

---

## Key Capabilities

1. **Physically Grounded CAN Telemetry & Fault Injection (`can_generator.py`)**
   - Generates coherent vehicle states (`speed`, `RPM`, `PRNDL gear`, `coolant_temp`, `fuel`, `14 ISO tell-tales`, MFD distractors) across **3 distinct cluster layouts** (`dual_dial_sport`, `central_speed_compact`, `hybrid_cockpit`) and **3 themes**.
   - Injects safety & HMI faults: analog-vs-digital speed discrepancy (`>= 25 km/h`), missing overheat warning at `>= 115 °C`, and illegal `PRNDL` vs. vehicle speed conflicts.

2. **2x Supersampled Anti-Aliased Renderer (`renderer.py`, `telltales.py`)**
   - Renders `2560x1080` cockpit frames downsampled via `LANCZOS` to `1280x540` with procedural ISO-7000 vector tell-tales, glowing needles, and **5 optical conditions**: `clean`, `sun_glare`, `night_dim`, `hud_clutter` (including unlit ghost icon silhouettes & distractor numbers), and `motion_haze`.

3. **5 Orthogonal Visual Reasoning Task Families (`task_factory.py`)**
   - `analog_needle_reading` (with digital speed masked on speedometer tasks to block OCR shortcuts)
   - `telltale_color_counting` (color-conditioned ISO symbol counting ignoring unlit ghost outlines)
   - `gauge_digital_discrepancy` (cross-region analog needle vs. digital readout comparison)
   - `safety_rule_compliance` (multi-signal visual rule auditing across coolant gauge, tell-tales, gear, and speed)
   - `temporal_state_delta` (two-frame `T0` vs. `T1` cluster change detection)

4. **Independent Verification & Anti-Leakage (`validator.py`)**
   - **Programmatic Visibility Proof:** Computes post-perturbation local luminance contrast (`ΔL`, contrast ratio) and pairwise bounding-box overlap (`IoU == 0`) on every rendered PNG; auto-adjusts glare if contrast falls below threshold.
   - **Symbolic Ground-Truth Oracle:** Ground truth is computed strictly from `CANState` telemetry—completely independent of evaluated models.
   - **Anti-Shortcut & Anti-Leakage Audits:** Verifies digital speed suppression on analog speed tasks and runs a text-only blind baseline proving images are strictly necessary.

5. **Pluggable VLM Evaluation & Visual Explorer (`evaluator.py`, `analytics.py`)**
   - Supports **Google Gemini**, **OpenAI / OpenRouter**, **Anthropic Claude** (multimodal & `--blind` text-only ablation), plus offline `oracle`, `blind`, and `cv` (naive HSV thresholding) baselines.
   - Exports `evaluation_summary.json`, Matplotlib degradation charts, and a standalone interactive `dashboard.html`.

---

## Quickstart

```bash
# 1. Install in editable mode
pip install -e ".[dev]"

# 2. Run automated test suite (set PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 if global Anaconda plugins conflict)
pytest
# On PowerShell if global langsmith plugin conflicts with Python 3.12:
# $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"; pytest -v

# 3. Run complete offline demo pipeline (generate -> validate -> baselines -> charts & dashboard)
clusterbench demo --out outputs/demo_run --per-family 6
```

### Evaluate Live Frontier Multimodal Models

Set an API key in your environment (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `ANTHROPIC_API_KEY`):

```bash
# Multimodal evaluation on Gemini / Gemma
clusterbench evaluate --dataset outputs/demo_run --model gemini:gemini-3.5-flash-lite
clusterbench evaluate --dataset outputs/demo_run --model gemini:gemma-4-31b-it

# Text-only blind ablation (proves zero text leakage)
clusterbench evaluate --dataset outputs/demo_run --model gemini:gemini-3.5-flash-lite --blind

# Compare GPT / Claude and rebuild charts + dashboard
clusterbench evaluate --dataset outputs/demo_run --model openai:gpt-4o-mini
clusterbench report --dataset outputs/demo_run
```

---

## Repository Structure

```text
clusterbench/
├── clusterbench/
│   ├── schema.py          # Typed CANState, VisibilityProof, ClusterTask, ModelPrediction schemas
│   ├── can_generator.py   # CAN telemetry, temporal pairs, and HMI fault injector
│   ├── telltales.py       # 14 procedural ISO-7000 automotive tell-tale vector icons
│   ├── renderer.py        # 2x supersampled multi-layout TFT renderer + optical perturbations
│   ├── validator.py       # Contrast/IoU visibility verifier + symbolic ground-truth audit
│   ├── task_factory.py    # 5 task families, auto visibility repair, JSONL/report exporter
│   ├── evaluator.py       # Gemini/OpenAI/Anthropic REST harness + Oracle/Blind/CV baselines
│   ├── analytics.py       # Accuracy breakdown charts + interactive HTML inspector dashboard
│   └── cli.py             # CLI entrypoints: generate, validate, evaluate, report, demo
├── docs/
│   ├── TECHNICAL_REPORT.md
│   └── DEMO_SCRIPT.md
└── tests/
```
