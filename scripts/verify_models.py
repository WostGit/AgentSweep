#!/usr/bin/env python3
"""Verify that all benchmark model IDs are real and publicly resolvable."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi
from transformers import AutoConfig

MODEL_IDS = {
    "base_1b": "Qwen/Qwen2.5-1.5B-Instruct",
    "base_3b": "Qwen/Qwen2.5-3B-Instruct",
    "base_7b": "Qwen/Qwen2.5-7B-Instruct",
    "assistant_speculative": "Qwen/Qwen2.5-0.5B-Instruct",
    "expert_math": "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "expert_code": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "expert_reasoning": "Qwen/Qwen2.5-3B-Instruct",
    "expert_qa": "Qwen/Qwen2.5-1.5B-Instruct",
}


def main() -> None:
    api = HfApi()
    rows = []

    for alias, model_id in MODEL_IDS.items():
        info = api.model_info(model_id)
        cfg = AutoConfig.from_pretrained(model_id)
        rows.append(
            {
                "alias": alias,
                "model_id": model_id,
                "private": bool(getattr(info, "private", False)),
                "sha": getattr(info, "sha", None),
                "pipeline_tag": getattr(info, "pipeline_tag", None),
                "architectures": getattr(cfg, "architectures", []),
                "model_type": getattr(cfg, "model_type", None),
            }
        )

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "model_verification.json"
    out_file.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Verified {len(rows)} model IDs; wrote {out_file}")


if __name__ == "__main__":
    main()
