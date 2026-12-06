"""ClusterBench CLI: generate, validate, evaluate, report, and run end-to-end demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from clusterbench.analytics import build_html_dashboard, compute_summary, generate_charts
from clusterbench.evaluator import (
    build_evaluator,
    evaluate_tasks,
    load_predictions,
    save_predictions,
)
from clusterbench.task_factory import generate_dataset, load_tasks
from clusterbench.validator import verify_task_integrity


def cmd_generate(args: argparse.Namespace) -> None:
    tasks, report = generate_dataset(
        output_dir=args.out,
        tasks_per_family=args.per_family,
        base_seed=args.seed,
    )
    print(f"Generated {len(tasks)} verified tasks in {args.out}")
    print(json.dumps(report, indent=2))


def cmd_validate(args: argparse.Namespace) -> None:
    root = Path(args.dataset)
    tasks = load_tasks(root)
    failures: dict[str, list[str]] = {}
    for t in tasks:
        issues = verify_task_integrity(t)
        if issues:
            failures[t.task_id] = issues

    print(f"Validated {len(tasks)} tasks from {root}: {len(tasks) - len(failures)}/{len(tasks)} passed.")
    if failures:
        print(json.dumps(failures, indent=2))
        raise SystemExit(1)


def cmd_evaluate(args: argparse.Namespace) -> None:
    root = Path(args.dataset)
    tasks = load_tasks(root)
    if args.limit and args.limit > 0:
        tasks = tasks[: args.limit]
    evaluator = build_evaluator(args.model, blind=args.blind)
    out_file = Path(args.out) if args.out else (root / "evals" / f"{evaluator.name}.jsonl")
    existing = load_predictions([out_file]) if (args.resume and out_file.exists()) else None
    preds = evaluate_tasks(
        tasks,
        root,
        evaluator,
        max_workers=args.workers,
        delay_s=args.delay,
        existing_predictions=existing,
        checkpoint_path=out_file,
        verbose=True,
    )
    save_predictions(preds, out_file)

    acc = sum(p.score for p in preds) / max(1, len(preds))
    print(f"[{evaluator.name}] Evaluated {len(preds)} tasks -> Accuracy: {acc * 100:.1f}% (saved to {out_file})")


def cmd_report(args: argparse.Namespace) -> None:
    root = Path(args.dataset)
    tasks = load_tasks(root)
    eval_dir = root / "evals"
    pred_files = sorted(eval_dir.glob("*.jsonl")) if eval_dir.exists() else []
    preds = load_predictions(pred_files) if pred_files else []
    summary = compute_summary(tasks, preds)

    val_path = root / "validation_report.json"
    val_report = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else {}

    summary_path = root / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    charts = generate_charts(summary, root / "charts")
    dash = build_html_dashboard(root, tasks, preds, summary, val_report)
    print(f"Summary saved: {summary_path}")
    print(f"Charts generated: {[str(c) for c in charts]}")
    print(f"Interactive dashboard: {dash}")


def cmd_demo(args: argparse.Namespace) -> None:
    """Run offline end-to-end pipeline: generate -> validate -> baseline evals -> charts & dashboard."""
    out = Path(args.out)
    tasks, val_report = generate_dataset(out, tasks_per_family=args.per_family, base_seed=args.seed)
    print(f"[1/4] Generated {len(tasks)} verified tasks.")

    for t in tasks:
        issues = verify_task_integrity(t)
        if issues:
            raise RuntimeError(f"Validation failed on {t.task_id}: {issues}")
    print("[2/4] Independent symbolic & visibility audit: 100% PASS.")

    eval_specs = [("oracle", False), ("blind", False), ("cv", False)]
    for spec in args.extra_models:
        eval_specs.append((spec, False))
        eval_specs.append((spec, True))

    all_preds = []
    for spec, is_blind in eval_specs:
        ev = build_evaluator(spec, blind=is_blind)
        preds = evaluate_tasks(tasks, out, ev, max_workers=args.workers)
        save_predictions(preds, out / "evals" / f"{ev.name}.jsonl")
        all_preds.extend(preds)
        acc = sum(p.score for p in preds) / max(1, len(preds))
        print(f"[3/4] Evaluated {ev.name}: {acc * 100:.1f}%")

    summary = compute_summary(tasks, all_preds)
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    charts = generate_charts(summary, out / "charts")
    dash = build_html_dashboard(out, tasks, all_preds, summary, val_report)
    print(f"[4/4] Report ready! Dashboard: {dash} | Charts: {len(charts)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clusterbench",
        description="ClusterBench: Deterministic Visual Task Factory for Automotive TFT Instrument Clusters",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate synthetic cluster images, questions, and symbolic ground truth")
    p_gen.add_argument("--out", default="outputs/dataset_v1", help="Output dataset directory")
    p_gen.add_argument("--per-family", type=int, default=6, help="Tasks per task family (5 families total)")
    p_gen.add_argument("--seed", type=int, default=2026, help="Base deterministic RNG seed")
    p_gen.set_defaults(func=cmd_generate)

    p_val = sub.add_parser("validate", help="Re-run independent visibility & symbolic ground-truth integrity audit")
    p_val.add_argument("--dataset", default="outputs/dataset_v1", help="Dataset directory")
    p_val.set_defaults(func=cmd_validate)

    p_eval = sub.add_parser("evaluate", help="Evaluate a model or baseline against the generated dataset")
    p_eval.add_argument("--dataset", default="outputs/dataset_v1", help="Dataset directory")
    p_eval.add_argument("--model", required=True, help="oracle|blind|cv|gemini:<id>|openai:<id>|openrouter:<id>|anthropic:<id>")
    p_eval.add_argument("--blind", action="store_true", help="Text-only blind ablation (omit image)")
    p_eval.add_argument("--limit", type=int, default=0, help="Evaluate first N tasks (0 = all)")
    p_eval.add_argument("--workers", type=int, default=1, help="Concurrent API workers (use 1 with --delay for strict RPM quotas)")
    p_eval.add_argument("--delay", type=float, default=0.0, help="Seconds to pause between sequential requests")
    p_eval.add_argument("--resume", action="store_true", help="Resume and retry only missing or failed API tasks in output file")
    p_eval.add_argument("--out", default=None, help="Output JSONL prediction path")
    p_eval.set_defaults(func=cmd_evaluate)

    p_rep = sub.add_parser("report", help="Generate summary JSON, Matplotlib charts, and HTML dashboard")
    p_rep.add_argument("--dataset", default="outputs/dataset_v1", help="Dataset directory")
    p_rep.set_defaults(func=cmd_report)

    p_demo = sub.add_parser("demo", help="Run full generate -> validate -> evaluate -> report pipeline")
    p_demo.add_argument("--out", default="outputs/demo_run", help="Output directory")
    p_demo.add_argument("--per-family", type=int, default=6, help="Tasks per family")
    p_demo.add_argument("--seed", type=int, default=2026, help="Base seed")
    p_demo.add_argument("--extra-models", nargs="*", default=[], help="Optional live VLM specs e.g. gemini:gemini-3.5-flash-lite")
    p_demo.add_argument("--workers", type=int, default=4, help="Concurrent API workers for extra models")
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
