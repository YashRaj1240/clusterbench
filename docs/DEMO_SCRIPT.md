# ClusterBench — 2.5-Minute Demo Video Script

1. **0:00–0:25 | The Real-World Problem**
   - Introduce `ClusterBench`: an automated Visual Task Factory for **Automotive TFT Instrument Clusters & HMI Safety Inspection**.
   - Explain why optical inspection errors matter (speed discrepancy faults, missed overheat warnings, sun glare washing out ISO tell-tales).

2. **0:25–0:55 | Deterministic Architecture (Zero VLM Ground-Truth Bias)**
   - Show `can_generator.py` → `renderer.py` → `validator.py`: CAN telemetry JSON drives a 2x supersampled multi-layout TFT renderer.
   - Highlight the **Anti-Shortcut & Visibility Proof**: digital speed is disabled during analog speed tasks, unlit ghost silhouettes challenge icon detectors, and every image passes automated pixel-level contrast + zero-IoU overlap validation.

3. **0:55–1:40 | Live End-to-End CLI Execution**
   - Run `clusterbench demo --out outputs/demo_run --per-family 6` in terminal.
   - Point out `validation_report.json` (`100% visibility pass rate`), `symbolic_oracle = 100%`, `text_only_random_baseline` (~chance, proving zero text leakage), and `naive_hsv_heuristic` failing under glare/clutter/multi-region tasks.
   - *(If API key configured)* Show `clusterbench evaluate --model gemini:gemini-2.5-flash` and `--blind` comparison.

4. **1:40–2:20 | Visual Showcase & Failure Findings (`dashboard.html`)**
   - Open `outputs/demo_run/dashboard.html` in the browser.
   - Filter across the 5 task families (`analog_needle_reading`, `telltale_color_counting`, `gauge_digital_discrepancy`, `safety_rule_compliance`, `temporal_state_delta`), zoom into a `sun_glare` / `hud_clutter` frame, and walk through the generated Matplotlib degradation charts (`charts/accuracy_by_family.png` and `charts/degradation_curves.png`).
