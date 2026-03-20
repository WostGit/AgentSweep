#!/usr/bin/env python3
"""Run a compact SLM agent efficiency sweep on CPU for CI reproducibility."""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from sklearn.linear_model import LinearRegression
except Exception:
    LinearRegression = None

DEFAULT_WATTS = 35.0
DEFAULT_PUE = 1.2

MODEL_SET = {
    "1b": "Qwen/Qwen2.5-1.5B-Instruct",
    "3b": "Qwen/Qwen2.5-3B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
}

ASSISTANT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

EXPERT_SET = {
    "math": "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "coding": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "reasoning": "Qwen/Qwen2.5-3B-Instruct",
    "qa": "Qwen/Qwen2.5-1.5B-Instruct",
}


@dataclass
class GenerationResult:
    text: str
    latency_s: float
    token_count: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-size", required=True, choices=sorted(MODEL_SET.keys()))
    p.add_argument("--variant", required=True, choices=["baseline", "quantized", "speculative", "moe_router"])
    p.add_argument("--tasks", default="benchmarks/slm_tasks.json")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--cpu-watts", type=float, default=DEFAULT_WATTS)
    p.add_argument("--pue", type=float, default=DEFAULT_PUE)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--repeat", type=int, default=1)
    return p.parse_args()


def read_tasks(path: str) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text())


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def score_answer(pred: str, target: str) -> float:
    p = normalize(pred)
    t = normalize(target)
    if not p or not t:
        return 0.0
    if t in p:
        return 1.0
    if p in t:
        return 0.8
    return 0.0


def maybe_bitsandbytes_config() -> BitsAndBytesConfig | None:
    try:
        return BitsAndBytesConfig(load_in_8bit=True)
    except Exception:
        return None


def load_model_and_tokenizer(model_id: str, quantized: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs: dict[str, Any] = {
        "device_map": "cpu",
        "torch_dtype": torch.float32,
        "low_cpu_mem_usage": True,
    }
    if quantized:
        bnb_config = maybe_bitsandbytes_config()
        if bnb_config is not None:
            kwargs["quantization_config"] = bnb_config
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model, tokenizer


def run_generate(model, tokenizer, prompt: str, max_new_tokens: int, temperature: float, assistant_model=None) -> GenerationResult:
    start = time.perf_counter()
    inputs = tokenizer(prompt, return_tensors="pt")

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "assistant_model": assistant_model,
    }
    if temperature > 0:
        generation_kwargs["temperature"] = temperature

    with torch.inference_mode():
        output = model.generate(**inputs, **generation_kwargs)

    latency_s = time.perf_counter() - start
    new_tokens = output[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return GenerationResult(text=text, latency_s=latency_s, token_count=int(new_tokens.shape[0]))


def get_cpu_model_name() -> str:
    try:
        if platform.system() == "Linux":
            return subprocess.check_output(
                "lscpu | sed -n 's/Model name:[[:space:]]*//p' | head -1",
                shell=True,
                text=True,
            ).strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def fit_frontier(df: pd.DataFrame) -> dict[str, float | str]:
    out: dict[str, float | str] = {}
    frontier = (
        df.groupby(["model_size", "variant"], as_index=False)
        .agg(acc=("accuracy", "mean"), latency=("latency_s", "mean"), energy=("energy_proxy_j", "mean"))
        .sort_values(["model_size", "variant"])
    )

    if LinearRegression and len(frontier) >= 3:
        x = frontier[["model_size"]].astype(float).values
        for col, key in [
            ("acc", "accuracy_vs_size_slope"),
            ("latency", "latency_vs_size_slope"),
            ("energy", "energy_vs_size_slope"),
        ]:
            y = frontier[[col]].astype(float).values
            model = LinearRegression().fit(x, y)
            out[key] = float(model.coef_[0][0])
    else:
        out["note"] = "Insufficient data for linear regression; use grouped means only."

    return out


def route_expert(task: str) -> str:
    return EXPERT_SET.get(task, EXPERT_SET["qa"])


def main() -> None:
    args = parse_args()
    model_id = MODEL_SET[args.model_size]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = read_tasks(args.tasks)

    quantized = args.variant in {"quantized", "moe_router"}
    model_cache: dict[str, Any] = {}

    def get_cached_model(mid: str, use_quantized: bool):
        key = f"{mid}|{'q' if use_quantized else 'f'}"
        if key not in model_cache:
            model_cache[key] = load_model_and_tokenizer(mid, quantized=use_quantized)
        return model_cache[key]

    base_model, base_tok = get_cached_model(model_id, use_quantized=quantized and args.variant == "quantized")

    assistant_model = None
    if args.variant == "speculative":
        assistant_model, _ = get_cached_model(ASSISTANT_MODEL, use_quantized=False)

    rows: list[dict[str, Any]] = []

    for _ in range(args.repeat):
        for item in tasks:
            selected_model_id = model_id
            model = base_model
            tok = base_tok
            if args.variant == "moe_router":
                selected_model_id = route_expert(item.get("task", "qa"))
                model, tok = get_cached_model(selected_model_id, use_quantized=True)

            result = run_generate(
                model,
                tok,
                item["prompt"],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                assistant_model=assistant_model,
            )
            acc = score_answer(result.text, item["answer"])
            energy_proxy_j = result.latency_s * args.cpu_watts * args.pue
            throughput = result.token_count / max(result.latency_s, 1e-6)

            rows.append(
                {
                    "task_id": item["id"],
                    "task": item.get("task", "unknown"),
                    "model_size": int(args.model_size.rstrip("b")),
                    "model_id": selected_model_id,
                    "variant": args.variant,
                    "answer": item["answer"],
                    "prediction": result.text,
                    "accuracy": acc,
                    "latency_s": result.latency_s,
                    "tokens_out": result.token_count,
                    "tok_per_s": throughput,
                    "energy_proxy_j": energy_proxy_j,
                }
            )

    df = pd.DataFrame(rows)
    by_variant = (
        df.groupby(["model_size", "variant"], as_index=False)
        .agg(
            accuracy=("accuracy", "mean"),
            latency_s=("latency_s", "mean"),
            tok_per_s=("tok_per_s", "mean"),
            energy_proxy_j=("energy_proxy_j", "mean"),
        )
        .sort_values(["model_size", "variant"])
    )
    by_variant["acc_per_joule"] = by_variant["accuracy"] / by_variant["energy_proxy_j"].clip(lower=1e-6)

    frontier = fit_frontier(df)

    csv_path = out_dir / f"slm_sweep_{args.model_size}_{args.variant}.csv"
    md_path = out_dir / f"slm_sweep_{args.model_size}_{args.variant}.md"
    meta_path = out_dir / f"slm_sweep_{args.model_size}_{args.variant}_meta.json"

    df.to_csv(csv_path, index=False)

    lines = [
        f"# SLM Agent Efficiency Sweep ({args.model_size}, {args.variant})",
        "",
        "## Environment",
        f"- CPU: {get_cpu_model_name()}",
        f"- Torch: {torch.__version__}",
        "",
        "## Aggregate Metrics",
        by_variant.to_markdown(index=False),
        "",
        "## 2026 Efficiency Frontier Trend (inference)",
    ]

    if frontier:
        for k, v in frontier.items():
            if isinstance(v, float):
                lines.append(f"- {k}: {v:.6f}")
            else:
                lines.append(f"- {k}: {v}")

    lines += [
        "",
        "## Notes",
        "- Energy is a proxy: `latency_seconds × cpu_watts × pue`.",
        "- Accuracy is exact/substring match over a compact multi-task CI suite.",
        "- MoE routing is task-aware expert selection over verified open models.",
    ]

    md_path.write_text("\n".join(lines) + "\n")

    meta = {
        "model_size": args.model_size,
        "variant": args.variant,
        "task_count": len(tasks),
        "cpu_watts": args.cpu_watts,
        "pue": args.pue,
        "accuracy_mean": float(df["accuracy"].mean()),
        "latency_mean": float(df["latency_s"].mean()),
        "energy_proxy_mean": float(df["energy_proxy_j"].mean()),
        "models_used": sorted(set(df["model_id"].tolist())),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
