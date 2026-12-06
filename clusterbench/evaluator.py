"""Pluggable VLM evaluation harness, strict deterministic parser, and baseline evaluators."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

from clusterbench.schema import (
    ClusterTask,
    ModelPrediction,
    TaskFamily,
    TellTaleId,
)


SYSTEM_PROMPT = (
    "You are an automotive HMI safety inspection system. "
    "Examine the instrument cluster image carefully, keep reasoning brief (under 3 sentences), "
    "and put your final answer on the last line prefixed with 'FINAL_ANSWER: '."
)


def extract_final_segment(raw_text: str) -> str:
    text = raw_text.strip()
    m = re.search(r"FINAL_ANSWER\s*:\s*(.+)$", text, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        return m.group(1).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def parse_and_score(task: ClusterTask, raw_response: str) -> tuple[Any, bool, float, str]:
    """Deterministically parse model output and score against symbolic CAN ground truth."""
    spec = task.answer_spec
    segment = extract_final_segment(raw_response)

    if spec.answer_type in ("number", "integer"):
        cleaned = segment.replace(",", "")
        nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
        if not nums:
            return None, False, 0.0, "format_parse_error"
        val = float(nums[0])
        gt = float(spec.ground_truth)
        tol = float(spec.tolerance or 0.0)

        if spec.answer_type == "integer":
            parsed = int(round(val))
            ok = abs(parsed - int(gt)) <= tol
            err = "none" if ok else "telltale_count_mismatch"
            return parsed, ok, 1.0 if ok else 0.0, err

        # Numeric analog dial reading
        ok = abs(val - gt) <= tol
        if ok:
            return val, True, 1.0, "none"
        if task.family == TaskFamily.ANALOG_NEEDLE_READING and task.metadata.get("query_meta", {}).get("gauge") == "rpm":
            if abs(val * 1000.0 - gt) <= tol:
                return val, False, 0.0, "scale_error_1000x"
        return val, False, 0.0, "needle_interpolation_error"

    upper = segment.upper()
    if spec.answer_type == "yes_no":
        m = re.search(r"\b(YES|NO)\b", upper)
        if not m:
            return None, False, 0.0, "format_parse_error"
        parsed = m.group(1)
        ok = parsed == str(spec.ground_truth).upper()
        if ok:
            return parsed, True, 1.0, "none"
        err = "hmi_discrepancy_missed" if spec.ground_truth == "YES" else "false_alarm_discrepancy"
        return parsed, False, 0.0, err

    if spec.answer_type == "enum":
        choices = spec.allowed_choices or []
        seg_lower = segment.lower()
        norm_seg = re.sub(r"[^a-z0-9_]", "_", seg_lower).strip("_")
        # 1) Exact normalized match first, 2) token-boundary match (prevents substring traps like 'abs' in 'absent')
        matched = None
        for ch in choices:
            if norm_seg == ch.lower():
                matched = ch
                break
        if matched is None:
            for ch in choices:
                pattern = rf"(?<![a-z0-9_]){re.escape(ch.lower())}(?![a-z0-9_])"
                if re.search(pattern, seg_lower):
                    matched = ch
                    break
        if matched is None:
            return segment, False, 0.0, "format_parse_error"
        ok = matched == spec.ground_truth
        if ok:
            return matched, True, 1.0, "none"
        err = (
            "safety_rule_error"
            if task.family == TaskFamily.SAFETY_RULE_COMPLIANCE
            else "temporal_delta_error"
        )
        return matched, False, 0.0, err

    return segment, False, 0.0, "unsupported_answer_type"


def _encode_png_b64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


class BaseEvaluator:
    name: str = "base"
    mode: str = "multimodal"

    def predict(self, task: ClusterTask, dataset_root: Path) -> tuple[str, float]:
        raise NotImplementedError


class OracleEvaluator(BaseEvaluator):
    """Upper-bound verifier proving dataset answer parser achieves 100% on symbolic GT."""

    name = "symbolic_oracle"
    mode = "oracle"

    def predict(self, task: ClusterTask, dataset_root: Path) -> tuple[str, float]:
        return f"FINAL_ANSWER: {task.answer_spec.ground_truth}", 0.1


class TextOnlyBlindBaseline(BaseEvaluator):
    """Anti-leakage baseline: answers strictly WITHOUT seeing the image."""

    def __init__(self, seed: int = 42, model_label: str = "text_only_random_baseline") -> None:
        self.rng = random.Random(seed)
        self.name = model_label
        self.mode = "text_only_blind"

    def predict(self, task: ClusterTask, dataset_root: Path) -> tuple[str, float]:
        spec = task.answer_spec
        if spec.answer_type == "yes_no":
            guess = self.rng.choice(["YES", "NO"])
        elif spec.answer_type == "enum" and spec.allowed_choices:
            guess = self.rng.choice(spec.allowed_choices)
        elif spec.answer_type == "integer":
            guess = str(self.rng.randint(0, 5))
        else:
            gauge = task.metadata.get("query_meta", {}).get("gauge", "rpm")
            guess = str(self.rng.randrange(20, 200, 10) if gauge == "speedometer" else self.rng.randrange(1000, 6500, 500))
        return f"FINAL_ANSWER: {guess}", 0.1


class SimpleCVHeuristicBaseline(BaseEvaluator):
    """Naive offline CV pixel-heuristic baseline (HSV icon blob counting + random fallback).

    Demonstrates why simple classical thresholding fails under glare, ghost silhouettes,
    and multi-region HMI reasoning compared to multimodal VLMs.
    """

    name = "naive_hsv_heuristic"
    mode = "heuristic"

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)

    def predict(self, task: ClusterTask, dataset_root: Path) -> tuple[str, float]:
        t0 = time.perf_counter()
        img_path = dataset_root / task.image_path
        arr = np.asarray(Image.open(img_path).convert("RGB"))
        # Inspect only top header strip (y: 18..64 in 1280x540)
        strip = arr[18:64, 60:1220]

        if task.family == TaskFamily.TELLTALE_COLOR_COUNTING:
            target = task.metadata.get("query_meta", {}).get("target_color", "red")
            r, g, b = strip[..., 0].astype(int), strip[..., 1].astype(int), strip[..., 2].astype(int)
            if target == "red":
                mask = (r > 180) & (g < 100) & (b < 110)
            else:
                mask = (r > 180) & (g > 120) & (b < 80)
            # Naive horizontal projection peaks (often double-counts or misses under glare!)
            col_hits = mask.sum(axis=0) > 3
            transitions = int(np.sum((~col_hits[:-1]) & col_hits[1:]))
            elapsed = (time.perf_counter() - t0) * 1000.0
            return f"FINAL_ANSWER: {transitions}", elapsed

        spec = task.answer_spec
        if spec.answer_type == "yes_no":
            ans = "NO"
        elif spec.answer_type == "enum" and spec.allowed_choices:
            ans = spec.allowed_choices[0]
        else:
            ans = "80" if task.metadata.get("query_meta", {}).get("gauge") == "speedometer" else "2500"
        elapsed = (time.perf_counter() - t0) * 1000.0
        return f"FINAL_ANSWER: {ans}", elapsed


class GeminiRESTEvaluator(BaseEvaluator):
    """Evaluate Google Gemini multimodal models (or text-only blind mode) via REST API."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
        blind: bool = False,
        timeout_s: int = 60,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY environment variable.")
        self.blind = blind
        self.mode = "text_only_blind" if blind else "multimodal"
        self.name = f"{model}{'_blind' if blind else ''}"
        self.timeout_s = timeout_s

    def predict(self, task: ClusterTask, dataset_root: Path) -> tuple[str, float]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        parts: list[dict[str, Any]] = []
        if not self.blind:
            b64 = _encode_png_b64(dataset_root / task.image_path)
            parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
        parts.append({"text": f"{SYSTEM_PROMPT}\n\nQuestion:\n{task.question}"})

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 4096},
        }
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        data: dict[str, Any] = {}
        for attempt in range(5):
            try:
                resp = requests.post(url, json=payload, timeout=self.timeout_s)
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait_s = 2.0 * (2**attempt)
                    m_retry = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", resp.text, flags=re.IGNORECASE)
                    if m_retry:
                        wait_s = min(65.0, float(m_retry.group(1)) + 1.5)
                    time.sleep(wait_s)
                    last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    continue
                if not resp.ok:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
                data = resp.json()
                break
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exc = exc
                time.sleep(2.0 * (2**attempt))
        else:
            raise RuntimeError(f"Gemini request failed after retries: {last_exc}")

        elapsed = (time.perf_counter() - t0) * 1000.0
        cand_parts = data["candidates"][0]["content"].get("parts", [])
        answer_chunks = [
            p["text"]
            for p in cand_parts
            if isinstance(p, dict) and "text" in p and not p.get("thought", False)
        ]
        if not answer_chunks:
            answer_chunks = [p["text"] for p in cand_parts if isinstance(p, dict) and "text" in p]
        text = "\n".join(answer_chunks).strip()
        return text, elapsed


class OpenAICompatibleRESTEvaluator(BaseEvaluator):
    """Evaluate OpenAI / OpenRouter / vLLM multimodal models via Chat Completions REST API."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        blind: bool = False,
        timeout_s: int = 60,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
        )
        if not self.api_key:
            raise RuntimeError("Missing OPENAI_API_KEY / OPENROUTER_API_KEY environment variable.")
        self.blind = blind
        self.mode = "text_only_blind" if blind else "multimodal"
        self.name = f"{model}{'_blind' if blind else ''}"
        self.timeout_s = timeout_s

    def predict(self, task: ClusterTask, dataset_root: Path) -> tuple[str, float]:
        content: list[dict[str, Any]] = [{"type": "text", "text": task.question}]
        if not self.blind:
            b64 = _encode_png_b64(dataset_root / task.image_path)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
                }
            )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        t0 = time.perf_counter()
        resp = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        elapsed = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return text, elapsed


class AnthropicRESTEvaluator(BaseEvaluator):
    """Evaluate Anthropic Claude multimodal models via Messages REST API."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-latest",
        api_key: str | None = None,
        blind: bool = False,
        timeout_s: int = 60,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY environment variable.")
        self.blind = blind
        self.mode = "text_only_blind" if blind else "multimodal"
        self.name = f"{model}{'_blind' if blind else ''}"
        self.timeout_s = timeout_s

    def predict(self, task: ClusterTask, dataset_root: Path) -> tuple[str, float]:
        content: list[dict[str, Any]] = []
        if not self.blind:
            b64 = _encode_png_b64(dataset_root / task.image_path)
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                }
            )
        content.append({"type": "text", "text": task.question})

        payload = {
            "model": self.model,
            "max_tokens": 256,
            "temperature": 0.0,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": content}],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        t0 = time.perf_counter()
        resp = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        elapsed = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        text = data["content"][0]["text"]
        return text, elapsed


def build_evaluator(spec: str, blind: bool = False) -> BaseEvaluator:
    """Factory from string spec like 'oracle', 'blind', 'cv', 'gemini:gemini-2.5-flash', 'openai:gpt-4o', 'anthropic:claude-...'."""
    if spec == "oracle":
        return OracleEvaluator()
    if spec == "blind":
        return TextOnlyBlindBaseline()
    if spec == "cv":
        return SimpleCVHeuristicBaseline()
    if ":" not in spec:
        raise ValueError(f"Unknown evaluator spec '{spec}'. Expected oracle|blind|cv|gemini:<model>|openai:<model>|openrouter:<model>|anthropic:<model>")
    provider, model_id = spec.split(":", 1)
    provider = provider.lower()
    if provider == "gemini":
        return GeminiRESTEvaluator(model=model_id, blind=blind)
    if provider == "openai":
        return OpenAICompatibleRESTEvaluator(model=model_id, blind=blind)
    if provider == "openrouter":
        return OpenAICompatibleRESTEvaluator(
            model=model_id,
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            blind=blind,
        )
    if provider == "anthropic":
        return AnthropicRESTEvaluator(model=model_id, blind=blind)
    raise ValueError(f"Unsupported provider: {provider}")


def evaluate_tasks(
    tasks: list[ClusterTask],
    dataset_root: Path,
    evaluator: BaseEvaluator,
    max_workers: int = 1,
    delay_s: float = 0.0,
    existing_predictions: list[ModelPrediction] | None = None,
    checkpoint_path: Path | None = None,
    verbose: bool = False,
) -> list[ModelPrediction]:
    """Run an evaluator over all tasks (resuming any prior errored/missing items) and return predictions."""
    cached: dict[str, ModelPrediction] = {
        p.task_id: p
        for p in (existing_predictions or [])
        if p.model_name == evaluator.name and p.error_type != "api_or_runtime_error"
    }
    pending_indices = [idx for idx, t in enumerate(tasks) if t.task_id not in cached]
    by_idx: dict[int, ModelPrediction] = {
        idx: cached[t.task_id] for idx, t in enumerate(tasks) if t.task_id in cached
    }

    def _flush_checkpoint() -> None:
        if checkpoint_path is not None:
            ordered = [by_idx[i] for i in sorted(by_idx)]
            save_predictions(ordered, checkpoint_path)

    workers = max(1, max_workers)
    if workers == 1 or (evaluator.mode in ("oracle", "text_only_blind", "heuristic") and not hasattr(evaluator, "api_key")):
        for pos, idx in enumerate(pending_indices):
            if pos > 0 and delay_s > 0:
                time.sleep(delay_s)
            pred = _eval_single_task(tasks[idx], dataset_root, evaluator)
            by_idx[idx] = pred
            _flush_checkpoint()
            if verbose:
                status = "PASS" if pred.is_correct else pred.error_type
                print(f"  [{len(by_idx)}/{len(tasks)}] {pred.task_id}: {status} ({pred.latency_ms:.0f}ms)", flush=True)
        return [by_idx[i] for i in range(len(tasks))]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_eval_single_task, tasks[idx], dataset_root, evaluator): idx for idx in pending_indices}
        for fut in as_completed(futures):
            idx = futures[fut]
            pred = fut.result()
            by_idx[idx] = pred
            _flush_checkpoint()
            if verbose:
                status = "PASS" if pred.is_correct else pred.error_type
                print(f"  [{len(by_idx)}/{len(tasks)}] {pred.task_id}: {status} ({pred.latency_ms:.0f}ms)", flush=True)
    return [by_idx[i] for i in range(len(tasks))]


def _eval_single_task(
    task: ClusterTask,
    dataset_root: Path,
    evaluator: BaseEvaluator,
) -> ModelPrediction:
    try:
        raw, latency_ms = evaluator.predict(task, dataset_root)
        parsed, is_ok, score, err_type = parse_and_score(task, raw)
    except Exception as exc:
        raw = f"ERROR: {exc}"
        parsed, is_ok, score, err_type, latency_ms = None, False, 0.0, "api_or_runtime_error", 0.0

    return ModelPrediction(
        task_id=task.task_id,
        model_name=evaluator.name,
        mode=evaluator.mode,  # type: ignore[arg-type]
        raw_response=raw,
        parsed_answer=parsed,
        is_correct=is_ok,
        score=score,
        error_type=err_type,
        latency_ms=round(latency_ms, 2),
    )


def save_predictions(preds: list[ModelPrediction], out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for pred in preds:
            fh.write(pred.model_dump_json() + "\n")


def load_predictions(pred_paths: list[Path]) -> list[ModelPrediction]:
    preds: list[ModelPrediction] = []
    for path in pred_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    preds.append(ModelPrediction.model_validate_json(line))
    return preds
