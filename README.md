# AgentSweep

This repo contains a reproducible GitHub Actions workflow for a **small-language-model (SLM) agent efficiency sweep** in CI.

## Workflow

- `.github/workflows/slm-agent-efficiency-sweep.yml`
- Matrix over model sizes **1B, 3B, 7B** and variants:
  - baseline
  - quantized (bitsandbytes)
  - speculative decoding
  - task-routed MoE experts on CPU
- Model IDs are validated against Hugging Face Hub before each matrix run (`scripts/verify_models.py`).

## Real models used

- `Qwen/Qwen2.5-1.5B-Instruct`
- `Qwen/Qwen2.5-3B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`
- Speculative assistant: `Qwen/Qwen2.5-0.5B-Instruct`
- Expert router models: `Qwen/Qwen2.5-Math-1.5B-Instruct`, `Qwen/Qwen2.5-Coder-1.5B-Instruct`, plus the base Qwen models

## Metrics reported

The sweep writes per-run artifacts under `results/` with:

- latency (seconds)
- task accuracy (compact exact/substring scoring)
- token throughput (tokens/s)
- energy proxy (`latency × cpu_watts × pue`)
- simple 2026 frontier trend summary (slope vs. model size)

## Local run

```bash
python -m pip install --upgrade pip
pip install torch transformers accelerate bitsandbytes pandas tabulate scikit-learn sentencepiece huggingface_hub
python scripts/verify_models.py
python scripts/slm_efficiency_sweep.py --model-size 1b --variant baseline
```
