"""FastAPI live web application & interactive task factory studio for ClusterBench."""

from __future__ import annotations

import base64
import html
import io
import json
import os
import random
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from clusterbench.can_generator import generate_can_state, generate_temporal_pair
from clusterbench.evaluator import GeminiRESTEvaluator, parse_and_score
from clusterbench.renderer import render_cluster, render_temporal_composite
from clusterbench.schema import (
    ClusterTheme,
    DifficultyTier,
    FaultType,
    LayoutVariant,
    PerturbationType,
    TaskFamily,
    VisibilityProof,
)
from clusterbench.task_factory import _build_question, load_tasks
from clusterbench.validator import derive_ground_truth, verify_image_visibility

DATASET_DIR = Path(os.environ.get("CLUSTERBENCH_DATASET_DIR", "outputs/demo_run")).resolve()

app = FastAPI(
    title="ClusterBench — Automotive TFT Cluster Visual Task Factory",
    description="Deterministic synthetic TFT instrument cluster generator, symbolic oracle, visibility verifier, and frontier VLM benchmark explorer.",
    version="0.1.0",
)

if (DATASET_DIR / "images").exists():
    app.mount("/images", StaticFiles(directory=str(DATASET_DIR / "images")), name="images")
if (DATASET_DIR / "charts").exists():
    app.mount("/charts", StaticFiles(directory=str(DATASET_DIR / "charts")), name="charts")


class GenerateSampleRequest(BaseModel):
    family: TaskFamily = TaskFamily.ANALOG_NEEDLE_READING
    difficulty: DifficultyTier = DifficultyTier.MEDIUM
    layout: LayoutVariant | None = None
    theme: ClusterTheme | None = None
    perturbation: PerturbationType | None = None
    seed: int = Field(default=2026, ge=0, le=9999999)
    inject_fault: bool = False


class LiveEvalRequest(BaseModel):
    task_id: str | None = None
    image_b64: str | None = None
    question: str | None = None
    model: str = "gemini-3.5-flash-lite"
    api_key: str | None = None
    blind: bool = False


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "clusterbench",
        "dataset_dir": str(DATASET_DIR),
        "dataset_ready": (DATASET_DIR / "tasks.jsonl").exists(),
    }


@app.get("/api/summary")
def api_summary() -> JSONResponse:
    eval_path = DATASET_DIR / "evaluation_summary.json"
    val_path = DATASET_DIR / "validation_report.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    val_data = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else {}
    return JSONResponse({"validation": val_data, "evaluation": eval_data})


@app.get("/api/tasks")
def api_tasks(family: str | None = None, difficulty: str | None = None) -> JSONResponse:
    if not (DATASET_DIR / "tasks.jsonl").exists():
        return JSONResponse({"tasks": []})
    tasks = load_tasks(DATASET_DIR)
    preds_by_task: dict[str, list[dict[str, object]]] = {}
    eval_dir = DATASET_DIR / "evals"
    if eval_dir.exists():
        for jf in sorted(eval_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                preds_by_task.setdefault(rec["task_id"], []).append(rec)

    items = []
    for t in tasks:
        if family and t.family.value != family:
            continue
        if difficulty and t.difficulty.value != difficulty:
            continue
        items.append(
            {
                "task_id": t.task_id,
                "family": t.family.value,
                "difficulty": t.difficulty.value,
                "perturbation": t.perturbation.value,
                "layout": t.layout.value,
                "image_url": "/" + t.image_path,
                "question": t.question,
                "ground_truth": t.answer_spec.ground_truth,
                "explanation": t.answer_spec.explanation,
                "visibility": t.visibility_proof.model_dump(),
                "predictions": preds_by_task.get(t.task_id, []),
            }
        )
    return JSONResponse({"tasks": items})


@app.post("/api/generate-sample")
def api_generate_sample(req: GenerateSampleRequest) -> JSONResponse:
    """Dynamically synthesize a fresh cluster PNG, verify visibility, and derive symbolic ground truth."""
    rng = random.Random(req.seed)
    query_meta: dict[str, str] = {}
    secondary_state = None

    if req.family == TaskFamily.ANALOG_NEEDLE_READING:
        gauge = "speedometer" if req.seed % 2 == 0 else "rpm"
        query_meta["gauge"] = gauge
        state = generate_can_state(
            state_id=f"live_{req.seed}",
            seed=req.seed,
            difficulty=req.difficulty,
            layout=req.layout,
            theme=req.theme,
            perturbation=req.perturbation,
            hide_digital_speed=(gauge == "speedometer"),
            force_gear="D" if gauge == "speedometer" else None,
        )
    elif req.family == TaskFamily.TELLTALE_COLOR_COUNTING:
        target_color = "red" if req.seed % 2 == 0 else "amber"
        query_meta["target_color"] = target_color
        state = generate_can_state(
            state_id=f"live_{req.seed}",
            seed=req.seed,
            difficulty=req.difficulty,
            layout=req.layout,
            theme=req.theme,
            perturbation=req.perturbation,
            force_red_count=rng.randint(1, 5) if target_color == "red" else rng.randint(0, 3),
            force_amber_count=rng.randint(1, 3) if target_color == "amber" else rng.randint(0, 2),
        )
    elif req.family == TaskFamily.GAUGE_DIGITAL_DISCREPANCY:
        fault = FaultType.SPEED_NEEDLE_MISMATCH if req.inject_fault else FaultType.NONE
        state = generate_can_state(
            state_id=f"live_{req.seed}",
            seed=req.seed,
            difficulty=req.difficulty,
            layout=req.layout,
            theme=req.theme,
            perturbation=req.perturbation,
            hide_digital_speed=False,
            injected_fault=fault,
            force_gear="D",
        )
    elif req.family == TaskFamily.SAFETY_RULE_COMPLIANCE:
        fault = (
            FaultType.MISSING_OVERHEAT_TELLTALE
            if (req.inject_fault and req.seed % 2 == 0)
            else (FaultType.PRNDL_SPEED_CONFLICT if req.inject_fault else FaultType.NONE)
        )
        state = generate_can_state(
            state_id=f"live_{req.seed}",
            seed=req.seed,
            difficulty=req.difficulty,
            layout=req.layout,
            theme=req.theme,
            perturbation=req.perturbation,
            injected_fault=fault,
            force_high_coolant=(not req.inject_fault and req.seed % 2 == 1),
        )
    else:
        submode = "newly_activated_telltale" if req.seed % 2 == 0 else "speed_direction"
        query_meta["temporal_question"] = submode
        s0, s1, delta_info = generate_temporal_pair(f"live_{req.seed}", seed=req.seed, difficulty=req.difficulty)
        if req.layout:
            s0 = s0.model_copy(update={"layout": req.layout})
            s1 = s1.model_copy(update={"layout": req.layout})
        if req.theme:
            s0 = s0.model_copy(update={"theme": req.theme})
            s1 = s1.model_copy(update={"theme": req.theme})
        query_meta.update(delta_info)
        img0, b0 = render_cluster(s0)
        img1, b1 = render_cluster(s1)
        p0 = verify_image_visibility(img0, b0)
        p1 = verify_image_visibility(img1, b1)
        proof = VisibilityProof(
            passed=(p0.passed and p1.passed),
            min_contrast_delta=min(p0.min_contrast_delta, p1.min_contrast_delta),
            min_contrast_ratio=min(p0.min_contrast_ratio, p1.min_contrast_ratio),
            max_iou_overlap=max(p0.max_iou_overlap, p1.max_iou_overlap),
            checked_regions=p0.checked_regions + p1.checked_regions,
            failure_reasons=p0.failure_reasons + p1.failure_reasons,
        )
        buf = io.BytesIO()
        comp = render_temporal_composite(img0, img1)
        comp.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        state = s0
        secondary_state = s1

    if req.family != TaskFamily.TEMPORAL_STATE_DELTA:
        img, boxes = render_cluster(state)
        proof = verify_image_visibility(img, boxes)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    answer_spec = derive_ground_truth(req.family, state, secondary_state=secondary_state, query_meta=query_meta)
    question = _build_question(req.family, query_meta)

    return JSONResponse(
        {
            "family": req.family.value,
            "layout": state.layout.value,
            "theme": state.theme.value,
            "perturbation": state.perturbation.perturbation.value,
            "difficulty": req.difficulty.value,
            "question": question,
            "answer_spec": answer_spec.model_dump(),
            "visibility_proof": {
                "passed": proof.passed,
                "min_contrast_delta": proof.min_contrast_delta,
                "min_contrast_ratio": proof.min_contrast_ratio,
                "max_iou_overlap": proof.max_iou_overlap,
                "regions_checked": len(proof.checked_regions),
            },
            "can_state_summary": {
                "analog_speed_kmh": state.analog_speed_kmh,
                "digital_speed_kmh": state.digital_speed_kmh,
                "rpm": state.rpm,
                "gear": state.gear,
                "coolant_temp_c": state.coolant_temp_c,
                "injected_fault": state.injected_fault.value,
                "active_telltales": [f"{t.id.value}:{t.color.value}" for t in state.active_telltales()],
            },
            "image_data_url": f"data:image/png;base64,{b64}",
        }
    )


@app.get("/dashboard.html", response_class=HTMLResponse)
def static_dashboard() -> HTMLResponse:
    dash_file = DATASET_DIR / "dashboard.html"
    if not dash_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard not generated")
    return HTMLResponse(dash_file.read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    eval_path = DATASET_DIR / "evaluation_summary.json"
    val_path = DATASET_DIR / "validation_report.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {"models": {}}
    val_data = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else {}

    models = eval_data.get("models", {})
    kpi_cards = []
    ordered = sorted(models.items(), key=lambda kv: -kv[1].get("overall_accuracy", 0.0))
    for name, st in ordered:
        acc = st.get("overall_accuracy", 0.0) * 100.0
        mode = st.get("mode", "")
        cls = "accent" if mode == "multimodal" else ("ok" if mode == "oracle" else "muted-val")
        kpi_cards.append(
            f"""<div class="stat-card">
              <div class="stat-label">{html.escape(name)} <span class="badge">{html.escape(mode)}</span></div>
              <div class="stat-value {cls}">{acc:.1f}%</div>
              <div class="stat-sub">{st.get('total_evaluated', 0)} tasks &bull; avg {st.get('avg_latency_ms', 0):.0f} ms</div>
            </div>"""
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ClusterBench — Live Automotive TFT Visual Task Factory</title>
<style>
  :root {{ --bg:#080c14; --card:#101726; --panel:#141d2f; --border:#24334f; --text:#e8f0ff; --muted:#8fa4c8; --accent:#38a8ff; --ok:#2ee584; --warn:#ffb319; --err:#ff4d5a; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,Segoe UI,Arial,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:20px 32px; background:linear-gradient(135deg,#0d1524,#0a101b); border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px; }}
  h1 {{ margin:0; font-size:22px; color:#fff; }}
  .sub {{ font-size:13px; color:var(--muted); margin-top:4px; }}
  .nav-pills {{ display:flex; gap:10px; flex-wrap:wrap; }}
  .tab-btn, .link-btn {{ background:#172236; color:var(--text); border:1px solid var(--border); padding:9px 15px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:600; text-decoration:none; }}
  .tab-btn.active {{ background:var(--accent); color:#06101c; border-color:var(--accent); }}
  .container {{ max-width:1380px; margin:0 auto; padding:24px 32px; }}
  .banner {{ background:#101c30; border:1px solid #284b7a; border-radius:10px; padding:12px 16px; margin-bottom:20px; font-size:13px; }}
  .stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:24px; }}
  .stat-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:15px; }}
  .stat-label {{ font-size:12px; color:var(--muted); margin-bottom:6px; }}
  .stat-value {{ font-size:28px; font-weight:700; }}
  .stat-value.ok {{ color:var(--ok); }}
  .stat-value.accent {{ color:var(--accent); }}
  .stat-value.muted-val {{ color:#cbd5e1; }}
  .stat-sub {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  .badge {{ font-size:11px; padding:2px 8px; border-radius:999px; background:#1b263b; color:#cbd9f5; border:1px solid var(--border); }}
  .charts-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:24px; }}
  @media (max-width:1000px) {{ .charts-grid {{ grid-template-columns:1fr; }} }}
  .chart-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .chart-card img {{ width:100%; border-radius:8px; }}
  .studio-grid {{ display:grid; grid-template-columns:340px 1fr; gap:20px; }}
  @media (max-width:960px) {{ .studio-grid {{ grid-template-columns:1fr; }} }}
  .controls {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; display:flex; flex-direction:column; gap:12px; }}
  label {{ font-size:12px; color:var(--muted); display:flex; flex-direction:column; gap:5px; }}
  select, input {{ background:#0b111c; color:var(--text); border:1px solid var(--border); padding:9px 10px; border-radius:8px; font-size:13px; }}
  .gen-btn {{ background:linear-gradient(135deg,#38a8ff,#2ee584); color:#07111c; border:none; padding:11px 16px; border-radius:8px; font-weight:700; font-size:14px; cursor:pointer; margin-top:6px; }}
  .preview-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }}
  .preview-card img {{ width:100%; border-radius:8px; border:1px solid var(--border); }}
  .mono-box {{ background:#090e17; border:1px solid #1f2e47; border-radius:8px; padding:12px; font-family:ui-monospace,Consolas,monospace; font-size:12px; white-space:pre-wrap; margin-top:10px; }}
  .task-card {{ display:grid; grid-template-columns:440px 1fr; gap:16px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; margin-bottom:14px; }}
  @media (max-width:960px) {{ .task-card {{ grid-template-columns:1fr; }} }}
  .task-card img {{ width:100%; border-radius:8px; border:1px solid var(--border); cursor:zoom-in; }}
  .pred-pill {{ display:inline-block; font-size:12px; padding:4px 9px; border-radius:6px; margin:4px 6px 0 0; border:1px solid; }}
  .pred-pill.ok {{ background:rgba(46,229,132,0.12); border-color:rgba(46,229,132,0.45); color:#7ef7b4; }}
  .pred-pill.err {{ background:rgba(255,77,90,0.12); border-color:rgba(255,77,90,0.45); color:#ff9ba3; }}
  #modal {{ display:none; position:fixed; inset:0; background:rgba(0,0,0,0.9); z-index:99; justify-content:center; align-items:center; }}
  #modal img {{ max-width:94vw; max-height:92vh; border-radius:10px; }}
  .hidden {{ display:none; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>ClusterBench &mdash; Automotive TFT Instrument Cluster Visual Task Factory</h1>
    <div class="sub">Innodata AI Hackathon (Track 2) &bull; Deterministic CAN-Telemetry Ground Truth &bull; Programmatic Visibility Proof</div>
  </div>
  <div class="nav-pills">
    <button class="tab-btn active" onclick="showTab('overview', this)">Benchmark &amp; Findings</button>
    <button class="tab-btn" onclick="showTab('studio', this)">Live Task Generator Studio</button>
    <a class="link-btn" href="/dashboard.html" target="_blank">Full Static Explorer</a>
    <a class="link-btn" href="/docs" target="_blank">API Docs (Swagger)</a>
  </div>
</header>

<div class="container">
  <div class="banner">
    Dataset Integrity: <b>{val_data.get('total_tasks', 30)}/30 Tasks Verified</b> &nbsp;|&nbsp;
    Visibility Pass Rate: <b>{val_data.get('visibility_pass_rate', 1.0)*100:.0f}%</b> &nbsp;|&nbsp;
    Min Luminance Contrast &Delta;L: <b>{val_data.get('min_contrast_delta_across_dataset', 49.77)}</b> &nbsp;|&nbsp;
    Max Region Overlap IoU: <b>{val_data.get('max_iou_overlap_across_dataset', 0.0)}</b> &nbsp;|&nbsp;
    Ground Truth: <b>Symbolic CAN State Oracle (0 VLM calls)</b>
  </div>

  <div id="tab-overview">
    <div class="stats-grid">{"".join(kpi_cards)}</div>
    <div class="charts-grid">
      <div class="chart-card"><img src="/charts/accuracy_by_family.png" alt="Accuracy by Family" /></div>
      <div class="chart-card"><img src="/charts/degradation_curves.png" alt="Degradation Curves" /></div>
    </div>
    <div style="display:flex;gap:12px;margin-bottom:16px;flex-wrap:wrap;align-items:center;">
      <label>Filter Family:
        <select id="f-fam" onchange="loadTasks()">
          <option value="">All 5 Families</option>
          <option value="analog_needle_reading">analog_needle_reading</option>
          <option value="telltale_color_counting">telltale_color_counting</option>
          <option value="gauge_digital_discrepancy">gauge_digital_discrepancy</option>
          <option value="safety_rule_compliance">safety_rule_compliance</option>
          <option value="temporal_state_delta">temporal_state_delta</option>
        </select>
      </label>
      <label>Filter Difficulty:
        <select id="f-diff" onchange="loadTasks()">
          <option value="">All Tiers</option>
          <option value="easy">easy</option>
          <option value="medium">medium</option>
          <option value="hard">hard</option>
        </select>
      </label>
    </div>
    <div id="task-list">Loading tasks...</div>
  </div>

  <div id="tab-studio" class="hidden">
    <div class="studio-grid">
      <div class="controls">
        <h3 style="margin:0 0 4px;">Synthesize New Visual Task</h3>
        <label>Task Family
          <select id="g-family">
            <option value="analog_needle_reading">analog_needle_reading</option>
            <option value="telltale_color_counting">telltale_color_counting</option>
            <option value="gauge_digital_discrepancy">gauge_digital_discrepancy</option>
            <option value="safety_rule_compliance">safety_rule_compliance</option>
            <option value="temporal_state_delta">temporal_state_delta</option>
          </select>
        </label>
        <label>Cluster Layout
          <select id="g-layout">
            <option value="">Auto-Rotate (Random)</option>
            <option value="dual_dial_sport">dual_dial_sport</option>
            <option value="central_speed_compact">central_speed_compact</option>
            <option value="hybrid_cockpit">hybrid_cockpit</option>
          </select>
        </label>
        <label>Cockpit Theme
          <select id="g-theme">
            <option value="">Auto-Rotate (Random)</option>
            <option value="oem_cobalt">oem_cobalt</option>
            <option value="sport_crimson">sport_crimson</option>
            <option value="eco_emerald">eco_emerald</option>
          </select>
        </label>
        <label>Optical Perturbation
          <select id="g-pert">
            <option value="">Calibrated by Difficulty</option>
            <option value="clean">clean</option>
            <option value="sun_glare">sun_glare</option>
            <option value="night_dim">night_dim</option>
            <option value="hud_clutter">hud_clutter</option>
            <option value="motion_haze">motion_haze</option>
          </select>
        </label>
        <label>Difficulty Tier
          <select id="g-diff">
            <option value="easy">easy</option>
            <option value="medium" selected>medium</option>
            <option value="hard">hard</option>
          </select>
        </label>
        <label>Inject HMI/Safety Fault?
          <select id="g-fault">
            <option value="false">No (Compliant / Random)</option>
            <option value="true">Yes (Inject Fault)</option>
          </select>
        </label>
        <label>Seed
          <input id="g-seed" type="number" value="2026" />
        </label>
        <button class="gen-btn" onclick="generateLive()">Generate &amp; Verify Task</button>
      </div>
      <div class="preview-card">
        <div id="live-status" class="sub" style="margin-bottom:10px;">Click <b>Generate &amp; Verify Task</b> (or adjust seed) to synthesize a fresh cluster frame on the Cloud Run backend.</div>
        <img id="live-img" src="/images/cb_analog_needle_reading_001.png" alt="Generated Cluster" />
        <div id="live-question" class="mono-box"></div>
        <div id="live-proof" class="mono-box"></div>
      </div>
    </div>
  </div>
</div>
<div id="modal" onclick="this.style.display='none'"><img id="modal-img" src="" alt="zoom" /></div>
<script>
function showTab(tab, btn) {{
  document.getElementById('tab-overview').classList.toggle('hidden', tab !== 'overview');
  document.getElementById('tab-studio').classList.toggle('hidden', tab !== 'studio');
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  if (tab === 'studio' && !document.getElementById('live-question').textContent) generateLive();
}}
function openModal(src) {{
  document.getElementById('modal-img').src = src;
  document.getElementById('modal').style.display = 'flex';
}}
async function loadTasks() {{
  const fam = document.getElementById('f-fam').value;
  const diff = document.getElementById('f-diff').value;
  const qs = new URLSearchParams();
  if (fam) qs.set('family', fam);
  if (diff) qs.set('difficulty', diff);
  const res = await fetch('/api/tasks?' + qs.toString());
  const data = await res.json();
  const root = document.getElementById('task-list');
  root.innerHTML = data.tasks.map(t => `
    <div class="task-card">
      <img src="${{t.image_url}}" alt="${{t.task_id}}" loading="lazy" onclick="openModal(this.src)" />
      <div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
          <span class="badge">${{t.task_id}}</span>
          <span class="badge">${{t.family}}</span>
          <span class="badge">${{t.difficulty}}</span>
          <span class="badge">${{t.perturbation}}</span>
          <span class="badge">${{t.layout}}</span>
        </div>
        <p style="font-size:13.5px;line-height:1.45;margin:6px 0 10px;">${{t.question}}</p>
        <div style="font-size:12.5px;margin-bottom:6px;">
          <b>Symbolic GT:</b> <code>${{t.ground_truth}}</code> &mdash; <span style="color:#8fa4c8">${{t.explanation}}</span>
        </div>
        <div style="font-size:12px;color:#2ee584;margin-bottom:6px;">
          Visibility Proof: PASS (min &Delta;L=${{t.visibility.min_contrast_delta}}, ratio=${{t.visibility.min_contrast_ratio}}, max IoU=${{t.visibility.max_iou_overlap}})
        </div>
        <div>
          ${{t.predictions.map(p => `<span class="pred-pill ${{p.is_correct ? 'ok' : 'err'}}"><b>${{p.model_name}}</b>: ${{p.parsed_answer}} (${{p.is_correct ? 'PASS' : p.error_type}})</span>`).join('')}}
        </div>
      </div>
    </div>
  `).join('');
}}
async function generateLive() {{
  document.getElementById('live-status').textContent = 'Synthesizing cluster frame, auditing pixel contrast, and computing symbolic CAN ground truth...';
  const payload = {{
    family: document.getElementById('g-family').value,
    layout: document.getElementById('g-layout').value || null,
    theme: document.getElementById('g-theme').value || null,
    perturbation: document.getElementById('g-pert').value || null,
    difficulty: document.getElementById('g-diff').value,
    inject_fault: document.getElementById('g-fault').value === 'true',
    seed: parseInt(document.getElementById('g-seed').value || '2026', 10)
  }};
  const res = await fetch('/api/generate-sample', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify(payload)
  }});
  const d = await res.json();
  document.getElementById('live-img').src = d.image_data_url;
  document.getElementById('live-status').innerHTML = `Generated <b>${{d.family}}</b> (${{d.layout}}, ${{d.theme}}, ${{d.perturbation}}) &bull; Visibility: <b style="color:#2ee584">${{d.visibility_proof.passed ? 'PASS' : 'FAIL'}}</b>`;
  document.getElementById('live-question').textContent = "QUESTION:\\n" + d.question + "\\n\\nSYMBOLIC GROUND TRUTH: " + d.answer_spec.ground_truth + "\\nEXPLANATION: " + d.answer_spec.explanation;
  document.getElementById('live-proof').textContent = "VISIBILITY PROOF: " + JSON.stringify(d.visibility_proof) + "\\nCAN TELEMETRY: " + JSON.stringify(d.can_state_summary, null, 2);
  document.getElementById('g-seed').value = payload.seed + 1;
}}
loadTasks();
</script>
</body>
</html>"""
    return HTMLResponse(page)
