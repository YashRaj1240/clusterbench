# ClusterBench Technical Report

## 1. Domain & Practical Impact
Modern digital **TFT Instrument Clusters** in passenger and commercial vehicles render real-time CAN-bus signals (speed, RPM, PRNDL gear state, coolant temperature, fuel level, ADAS indicators, and ISO-7000 warning tell-tales). Automated camera-based Hardware-in-the-Loop (HIL) display verification and multimodal driver-monitoring/diagnostic agents increasingly inspect cluster frames visually.

Visual errors in this domain carry direct safety consequences:
- Failing to detect an **analog-to-digital speed mismatch** (`>= 15 km/h`) masks cluster firmware faults.
- Missing a **critical overheat condition** (`coolant >= 115 °C`) when the warning icon fails to illuminate creates engine/safety hazards.
- Misreading analog dials or miscounting **red vs. amber tell-tales** under windshield glare or backlit ghost-icon bleed invalidates automated HMI sign-off.

## 2. Independent Ground-Truth Establishment & Validation Methodology
Unlike LLM-as-a-judge synthetic pipelines where an AI guesses answers from generated images (creating circular bias), `ClusterBench` establishes ground truth **before rendering**:

1. **Symbolic CAN State First (`CANState` JSON):** Every cluster image is compiled from a deterministic telemetry snapshot and optional fault-injection specification.
2. **Independent Symbolic Oracle (`derive_ground_truth`):** Answers are computed strictly from the CAN telemetry dictionary using explicit mathematical and automotive safety rules—zero multimodal or text LLMs participate in ground-truth creation.
3. **Post-Perturbation Pixel Visibility Proof (`verify_image_visibility`):**
   - After 2x supersampled rendering and optical perturbations (`sun_glare`, `night_dim`, `hud_clutter`, `motion_haze`), the validator inspects the exact final `1280x540` pixel regions inside every evidence bounding box.
   - It computes local luminance delta ($L_{98} - L_{15}$) and WCAG-style contrast ratio, rejecting/adjusting any sample where glare washes out an icon below threshold (`ΔL < 30` or `ratio < 1.9`), and proves pairwise `IoU <= 0.01` across evidence regions.
4. **Anti-Shortcut & Anti-Leakage Controls:**
   - **Digital Masking:** On analog speedometer tasks, `hide_digital_speed=True` replaces the numeric speed box with a drive-mode badge so models cannot cheat via OCR.
   - **Ghost Tell-Tale Silhouettes:** Medium/hard tasks render unlit backlit icon outlines (`alpha ~ 16%`) so models cannot rely on naive edge detection.
   - **Blind Ablation Baseline (`--blind`):** Evaluates models without images to verify that wording alone yields only chance-level accuracy.

## 3. Task Family Diversity Strategy
`ClusterBench` enforces **5 orthogonal visual capabilities** across **3 cluster layouts** and **3 difficulty tiers**:
1. `analog_needle_reading` — Continuous angular needle interpolation on circular scales (`km/h` or `x1000 RPM`).
2. `telltale_color_counting` — Fine-grained ISO icon & color classification ignoring unlit ghosts and non-target colors.
3. `gauge_digital_discrepancy` — Cross-region consistency check between analog geometry and printed numeric digits.
4. `safety_rule_compliance` — Multi-hop composition across coolant bar threshold (`>= 115 °C`), red tell-tale presence, PRNDL gear, and speed.
5. `temporal_state_delta` — Comparative inspection across stacked `T0` vs. `T1` cluster frames.

## 4. Failure Taxonomy Tracked by Evaluator
Every incorrect model prediction is categorized deterministically into one of:
- `scale_error_1000x` (e.g., reading `2.5` instead of `2500` RPM)
- `needle_interpolation_error`
- `telltale_count_mismatch`
- `hmi_discrepancy_missed` / `false_alarm_discrepancy`
- `safety_rule_error`
- `temporal_delta_error`
- `format_parse_error`

## 5. Empirical Evaluation Findings (`outputs/demo_run`, N = 30 tasks)

| Model / Baseline | Mode | Evaluated | Overall Acc | Analog Needle | Tell-Tale Counting | HMI Discrepancy | Safety Rules | Temporal Delta |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `symbolic_oracle` | `oracle` | 30/30 | **100.0%** | 100% | 100% | 100% | 100% | 100% |
| `gemini-3.5-flash-lite` | `multimodal` | 30/30 | **83.3%** | 66.7% | 50.0% | 100% | 100% | 100% |
| `gemini-3.1-flash-lite-preview` | `multimodal` | 30/30 | **83.3%** | 50.0% | 66.7% | 100% | 100% | 100% |
| `gemini-3.1-flash-lite-preview_blind` | `text_only_blind` | 30/30 | **26.7%** | 0.0% | 16.7% | 50.0% | 50.0% | 16.7% |
| `text_only_random_baseline` | `text_only_blind` | 30/30 | **26.7%** | 0.0% | 16.7% | 66.7% | 33.3% | 16.7% |
| `naive_hsv_heuristic` | `heuristic` | 30/30 | **23.3%** | 0.0% | 16.7% | 50.0% | 50.0% | 0.0% |
| `gemini-3.5-flash-lite_blind` | `text_only_blind` | 30/30 | **16.7%** | 0.0% | 0.0% | 33.3% | 50.0% | 0.0% |

### Key Strengths & Weaknesses Uncovered
1. **Strict Visual Necessity Proven (+56.6% to +66.6% Blind Gap):** Both Gemini models collapse to chance level when evaluated in `--blind` text-only mode (`16.7%` and `26.7%` vs. `83.3%` with images), proving zero prompt leakage.
2. **Strength — Digital/Symbolic Cross-Checks & Temporal Transitions:** Both Flash-Lite VLMs scored **100%** on `gauge_digital_discrepancy`, `safety_rule_compliance`, and `temporal_state_delta`.
3. **Weakness #1 — Fine-Grained Analog Needle Interpolation (`50.0%–66.7%`):** When digital speed readouts are suppressed, lightweight VLMs frequently misread intermediate minor ticks (e.g., `needle_interpolation_error` errors of `5–15 km/h` or `500 RPM`).
4. **Weakness #2 — Dense Tell-Tale Color Counting Under Ghost Silhouettes (`50.0%–66.7%`):** Under `hud_clutter` and `sun_glare`, lightweight VLMs confuse illuminated red vs. amber ISO icons or overlook dimly lit red icons alongside unlit ghost silhouettes (`telltale_count_mismatch`).
5. **Optical Degradation:** `gemini-3.5-flash-lite` drops monotonically from **100%** (`easy` / `clean`) to **80%** (`medium`) and **70%** (`hard`, `66.7%` under `night_dim`, `75%` under `hud_clutter` & `motion_haze`). `gemini-3.1-flash-lite-preview` drops to **50%** under `motion_haze`.
6. **Higher-Tier Reference Observation:** On a partial 19-task sample before hitting the free-tier 20-RPD limit (`gemini-3.5-flash.partial19.jsonl`), `gemini-3.5-flash` achieved **18/19 (94.7%)**—solving all 6/6 `analog_needle_reading` and 6/6 `telltale_color_counting` tasks while triggering one `false_alarm_discrepancy` on `cb_gauge_digital_discrepancy_001`.

