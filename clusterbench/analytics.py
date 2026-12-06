"""Evaluation analytics, Matplotlib visual reports, and standalone HTML explorer dashboard."""

from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clusterbench.schema import ClusterTask, ModelPrediction


def compute_summary(
    tasks: list[ClusterTask],
    predictions: list[ModelPrediction],
) -> dict[str, Any]:
    """Aggregate accuracy across models, task families, difficulty tiers, perturbations, and error modes."""
    task_map = {t.task_id: t for t in tasks}
    by_model: dict[str, list[ModelPrediction]] = defaultdict(list)
    for p in predictions:
        by_model[p.model_name].append(p)

    summary: dict[str, Any] = {"models": {}}
    for model_name, preds in by_model.items():
        n = len(preds)
        overall_acc = sum(p.score for p in preds) / max(1, n)

        by_family: dict[str, list[float]] = defaultdict(list)
        by_diff: dict[str, list[float]] = defaultdict(list)
        by_perturb: dict[str, list[float]] = defaultdict(list)
        error_counts: dict[str, int] = defaultdict(int)

        for p in preds:
            t = task_map.get(p.task_id)
            if t is None:
                continue
            by_family[t.family.value].append(p.score)
            by_diff[t.difficulty.value].append(p.score)
            by_perturb[t.perturbation.value].append(p.score)
            if not p.is_correct:
                error_counts[p.error_type] += 1

        summary["models"][model_name] = {
            "mode": preds[0].mode if preds else "unknown",
            "total_evaluated": n,
            "overall_accuracy": round(overall_acc, 4),
            "avg_latency_ms": round(sum(p.latency_ms for p in preds) / max(1, n), 2),
            "by_family": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_family.items())},
            "by_difficulty": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_diff.items())},
            "by_perturbation": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_perturb.items())},
            "error_taxonomy": dict(sorted(error_counts.items(), key=lambda kv: -kv[1])),
        }

    return summary


def generate_charts(summary: dict[str, Any], charts_dir: Path) -> list[Path]:
    """Create dark-themed, high-contrast Matplotlib charts summarizing benchmark performance."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    raw_models = list(summary.get("models", {}).keys())
    if not raw_models:
        return []

    # Sort semantically: oracle -> multimodal models -> heuristic -> blind baselines
    mode_rank = {"oracle": 0, "multimodal": 1, "heuristic": 2, "text_only_blind": 3}
    models = sorted(
        raw_models,
        key=lambda m: (mode_rank.get(summary["models"][m].get("mode", ""), 4), m),
    )

    plt.rcParams.update(
        {
            "figure.facecolor": "#0d131f",
            "axes.facecolor": "#121a2a",
            "axes.edgecolor": "#2c3d59",
            "axes.labelcolor": "#e2ecff",
            "text.color": "#e2ecff",
            "xtick.color": "#b7c8e6",
            "ytick.color": "#b7c8e6",
            "grid.color": "#1f2c42",
        }
    )

    palette = [
        "#2ee584",  # emerald
        "#38a8ff",  # sky blue
        "#ffb319",  # amber
        "#a78bfa",  # violet
        "#22d3ee",  # cyan
        "#f472b6",  # pink
        "#ff4d5a",  # coral red
        "#94a3b8",  # slate
    ]
    out_paths: list[Path] = []

    # 1. Accuracy by Task Family
    families = sorted(
        {fam for m in models for fam in summary["models"][m]["by_family"].keys()}
    )
    if families:
        fig, ax = plt.subplots(figsize=(12.2, 5.8), dpi=160)
        x = list(range(len(families)))
        width = min(0.22, 0.82 / max(1, len(models)))
        for idx, m in enumerate(models):
            vals = [summary["models"][m]["by_family"].get(f, 0.0) * 100.0 for f in families]
            offsets = [xi + (idx - (len(models) - 1) / 2.0) * width for xi in x]
            bars = ax.bar(offsets, vals, width=width * 0.90, label=m, color=palette[idx % len(palette)])
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 2.0,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([f.replace("_", "\n") for f in families], fontsize=9)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("ClusterBench Accuracy Across 5 Visual Task Families", fontsize=13, fontweight="bold", pad=12)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=min(4, len(models)),
            frameon=True,
            facecolor="#101827",
            edgecolor="#2c3d59",
            fontsize=8,
        )
        fig.tight_layout()
        p1 = charts_dir / "accuracy_by_family.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(p1)

    # 2. Degradation Across Difficulty Tiers & Optical Perturbations
    diffs = [d for d in ("easy", "medium", "hard") if any(d in summary["models"][m]["by_difficulty"] for m in models)]
    perturbs = sorted({pt for m in models for pt in summary["models"][m]["by_perturbation"].keys()})
    if diffs or perturbs:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=160)
        for idx, m in enumerate(models):
            col = palette[idx % len(palette)]
            is_blind = summary["models"][m].get("mode") in ("text_only_blind", "heuristic")
            ls = "--" if is_blind else "-"
            if diffs:
                y_d = [summary["models"][m]["by_difficulty"].get(d, 0.0) * 100.0 for d in diffs]
                ax1.plot(diffs, y_d, marker="o", linestyle=ls, linewidth=2.2, label=m, color=col)
            if perturbs:
                y_p = [summary["models"][m]["by_perturbation"].get(pt, 0.0) * 100.0 for pt in perturbs]
                ax2.plot([pt.replace("_", "\n") for pt in perturbs], y_p, marker="s", linestyle=ls, linewidth=2.1, label=m, color=col)

        ax1.set_ylim(0, 110)
        ax1.set_title("Accuracy by Difficulty Tier", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Accuracy (%)")
        ax1.grid(True, linestyle="--", alpha=0.5)

        ax2.set_ylim(0, 110)
        ax2.set_title("Accuracy by Optical Perturbation", fontsize=11, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.5)

        handles, labels = ax2.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=min(4, len(models)),
            frameon=True,
            facecolor="#101827",
            edgecolor="#2c3d59",
            fontsize=8,
        )
        fig.tight_layout()
        p2 = charts_dir / "degradation_curves.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(p2)

    return out_paths


def build_html_dashboard(
    dataset_root: Path,
    tasks: list[ClusterTask],
    predictions: list[ModelPrediction],
    summary: dict[str, Any],
    validation_report: dict[str, Any] | None = None,
    out_html: Path | None = None,
) -> Path:
    """Build a standalone interactive HTML dashboard inspecting tasks, visibility proofs, and VLM failures."""
    target = out_html or (dataset_root / "dashboard.html")
    preds_by_task: dict[str, list[ModelPrediction]] = defaultdict(list)
    for p in predictions:
        preds_by_task[p.task_id].append(p)

    model_cards = []
    for m_name, m_stats in summary.get("models", {}).items():
        acc_pct = m_stats["overall_accuracy"] * 100.0
        err_badges = " ".join(
            f"<span class='tag err'>{html.escape(k)}: {v}</span>"
            for k, v in m_stats.get("error_taxonomy", {}).items()
        ) or "<span class='tag ok'>Zero errors</span>"
        model_cards.append(
            f"""
            <div class="stat-card">
              <div class="stat-label">{html.escape(m_name)} <span class="badge">{html.escape(m_stats['mode'])}</span></div>
              <div class="stat-value">{acc_pct:.1f}%</div>
              <div class="stat-sub">{m_stats['total_evaluated']} tasks | avg {m_stats['avg_latency_ms']:.1f} ms</div>
              <div class="err-row">{err_badges}</div>
            </div>
            """
        )

    val_info = validation_report or {}
    val_banner = (
        f"Total Tasks: <b>{val_info.get('total_tasks', len(tasks))}</b> &nbsp;|&nbsp; "
        f"Visibility Pass Rate: <b>{val_info.get('visibility_pass_rate', 1.0) * 100:.0f}%</b> &nbsp;|&nbsp; "
        f"Min Contrast Delta: <b>{val_info.get('min_contrast_delta_across_dataset', 'N/A')}</b> &nbsp;|&nbsp; "
        f"Max IoU Overlap: <b>{val_info.get('max_iou_overlap_across_dataset', 0.0)}</b> &nbsp;|&nbsp; "
        f"Ground Truth: <b>Symbolic CAN State Oracle (0 VLM calls)</b>"
    )

    task_rows = []
    for t in tasks:
        t_preds = preds_by_task.get(t.task_id, [])
        pred_cells = []
        for p in t_preds:
            cls = "ok" if p.is_correct else "err"
            pred_cells.append(
                f"<div class='pred-pill {cls}'><b>{html.escape(p.model_name)}</b>: "
                f"{html.escape(str(p.parsed_answer))} "
                f"({'PASS' if p.is_correct else html.escape(p.error_type)})</div>"
            )
        preds_html = "".join(pred_cells) or "<span class='muted'>No evaluations run yet</span>"
        vp = t.visibility_proof
        task_rows.append(
            f"""
            <div class="task-card" data-family="{html.escape(t.family.value)}" data-difficulty="{html.escape(t.difficulty.value)}" data-perturb="{html.escape(t.perturbation.value)}">
              <div class="task-media">
                <img src="{html.escape(t.image_path)}" alt="{html.escape(t.task_id)}" loading="lazy" onclick="openModal(this.src)" />
              </div>
              <div class="task-body">
                <div class="task-meta">
                  <span class="badge id">{html.escape(t.task_id)}</span>
                  <span class="badge fam">{html.escape(t.family.value)}</span>
                  <span class="badge diff-{html.escape(t.difficulty.value)}">{html.escape(t.difficulty.value.upper())}</span>
                  <span class="badge pert">{html.escape(t.perturbation.value)}</span>
                  <span class="badge">{html.escape(t.layout.value)}</span>
                </div>
                <p class="question">{html.escape(t.question)}</p>
                <div class="gt-box">
                  <b>Symbolic GT:</b> <code>{html.escape(str(t.answer_spec.ground_truth))}</code>
                  <span class="muted">— {html.escape(t.answer_spec.explanation)}</span>
                </div>
                <div class="vis-box">
                  Visibility Proof: <b>{'PASS' if vp.passed else 'FAIL'}</b>
                  (min ΔL={vp.min_contrast_delta}, min ratio={vp.min_contrast_ratio}, max IoU={vp.max_iou_overlap})
                </div>
                <div class="preds-box">{preds_html}</div>
              </div>
            </div>
            """
        )

    families_opts = "".join(
        f"<option value='{html.escape(f)}'>{html.escape(f)}</option>"
        for f in sorted({t.family.value for t in tasks})
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ClusterBench — Automotive TFT Cluster Visual Task Factory</title>
<style>
  :root {{ --bg:#0b0f17; --card:#121927; --border:#25334d; --text:#e6efff; --muted:#8fa4c8; --accent:#38a8ff; --ok:#2ee584; --err:#ff4d5a; }}
  body {{ margin:0; font-family:Inter,Segoe UI,Arial,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:24px 32px; border-bottom:1px solid var(--border); background:#0f1623; }}
  h1 {{ margin:0 0 6px; font-size:24px; color:#fff; }}
  .subtitle {{ color:var(--muted); font-size:14px; }}
  .container {{ max-width:1380px; margin:0 auto; padding:24px 32px; }}
  .val-banner {{ background:#111d30; border:1px solid #2b4a78; border-radius:10px; padding:12px 16px; margin-bottom:20px; font-size:13px; }}
  .stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:16px; margin-bottom:24px; }}
  .stat-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .stat-label {{ font-size:13px; color:var(--muted); margin-bottom:6px; }}
  .stat-value {{ font-size:30px; font-weight:700; color:var(--accent); }}
  .stat-sub {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  .err-row {{ margin-top:10px; display:flex; flex-wrap:wrap; gap:6px; }}
  .filters {{ display:flex; gap:12px; flex-wrap:wrap; margin-bottom:20px; align-items:center; }}
  select {{ background:var(--card); color:var(--text); border:1px solid var(--border); padding:8px 12px; border-radius:8px; }}
  .task-card {{ display:grid; grid-template-columns:460px 1fr; gap:18px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }}
  @media (max-width: 960px) {{ .task-card {{ grid-template-columns:1fr; }} }}
  .task-media img {{ width:100%; border-radius:8px; border:1px solid var(--border); cursor:zoom-in; }}
  .task-meta {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }}
  .badge {{ font-size:11px; padding:3px 8px; border-radius:999px; background:#1b263b; color:#cbd9f5; border:1px solid var(--border); }}
  .badge.id {{ color:#38a8ff; font-weight:600; }}
  .badge.diff-easy {{ border-color:#2ee584; color:#2ee584; }}
  .badge.diff-medium {{ border-color:#ffb319; color:#ffb319; }}
  .badge.diff-hard {{ border-color:#ff4d5a; color:#ff4d5a; }}
  .question {{ font-size:14px; line-height:1.5; margin:8px 0 12px; white-space:pre-line; }}
  .gt-box {{ background:#0d1420; padding:10px 12px; border-radius:8px; border:1px solid #20304a; font-size:13px; margin-bottom:8px; }}
  .vis-box {{ font-size:12px; color:var(--ok); margin-bottom:10px; }}
  .preds-box {{ display:flex; flex-wrap:wrap; gap:8px; }}
  .pred-pill {{ font-size:12px; padding:5px 10px; border-radius:6px; border:1px solid var(--border); }}
  .pred-pill.ok, .tag.ok {{ background:rgba(46,229,132,0.12); border-color:rgba(46,229,132,0.45); color:#7ef7b4; }}
  .pred-pill.err, .tag.err {{ background:rgba(255,77,90,0.12); border-color:rgba(255,77,90,0.45); color:#ff9ba3; }}
  .tag {{ font-size:11px; padding:2px 7px; border-radius:6px; border:1px solid; }}
  .muted {{ color:var(--muted); }}
  #modal {{ display:none; position:fixed; inset:0; background:rgba(0,0,0,0.88); z-index:99; justify-content:center; align-items:center; }}
  #modal img {{ max-width:94vw; max-height:92vh; border-radius:10px; }}
</style>
</head>
<body>
<header>
  <h1>ClusterBench — Automotive TFT Instrument Cluster Visual Task Factory</h1>
  <div class="subtitle">Deterministic CAN-Telemetry Ground Truth &bull; Programmatic Visibility Proof &bull; Frontier VLM Safety Evaluation</div>
</header>
<div class="container">
  <div class="val-banner">{val_banner}</div>
  <div class="stats-grid">{"".join(model_cards)}</div>
  <div class="filters">
    <label>Task Family:
      <select id="f-family" onchange="applyFilters()"><option value="">All</option>{families_opts}</select>
    </label>
    <label>Difficulty:
      <select id="f-diff" onchange="applyFilters()"><option value="">All</option><option value="easy">easy</option><option value="medium">medium</option><option value="hard">hard</option></select>
    </label>
  </div>
  <div id="tasks-container">{"".join(task_rows)}</div>
</div>
<div id="modal" onclick="this.style.display='none'"><img id="modal-img" src="" alt="zoom" /></div>
<script>
function openModal(src) {{
  document.getElementById('modal-img').src = src;
  document.getElementById('modal').style.display = 'flex';
}}
function applyFilters() {{
  const fam = document.getElementById('f-family').value;
  const diff = document.getElementById('f-diff').value;
  document.querySelectorAll('.task-card').forEach(el => {{
    const okFam = !fam || el.dataset.family === fam;
    const okDiff = !diff || el.dataset.difficulty === diff;
    el.style.display = (okFam && okDiff) ? 'grid' : 'none';
  }});
}}
</script>
</body>
</html>"""
    target.write_text(doc, encoding="utf-8")
    return target
