# Tokeneffect

Research on how **tokens** affect LLM behavior, paired-compared across a US model (**Gemma 4**, Google, SentencePiece) and a Chinese model (**Qwen 3.5**, Alibaba, BPE, 201 languages).

Three linked questions:

1. **Glitch / jailbreak tokens** — do SolidGoldMagikarp-style under-trained tokens, and cross-lingual *byte-smuggling* tokens (strings that look like a word but decode as bytes of another language), break instruction-following?
2. **Multilingual system prompts** — when a system prompt mixes 2, 3, 4+ languages (English / Chinese / Thai), how does instruction-following degrade, and does the *ratio* matter?
3. **Which language dominates** — when all three appear together, which one does the model actually follow?

Hardware target: **NVIDIA RTX 4070 Ti (12 GB VRAM)**.

## Models

| Phase | Gemma 4 (Google) | Qwen 3.5 (Alibaba) |
|---|---|---|
| A — param-matched bf16 | `google/gemma-4-E4B-it` (~9 GB) | `Qwen/Qwen3.5-4B` (~8 GB) |
| B — VRAM-matched quant | `unsloth/gemma-4-26B-A4B-it-GGUF` Q4 / Q3 | `Qwen/Qwen3.5-9B` AWQ/Int4 (~6 GB) |

## Layout

```
src/tokeneffect/        core modules
  config.py             .env loader, model registry, device check
  loader.py             HF load helpers (bf16 + GGUF)
  tokenizer_probe.py    E1: vocab dump + script classifier
  smuggle.py            cross-lingual byte-smuggled string finder
  glitch_miner.py       E2: gradient-based glitch-token search
  multilingual_prompts.py  E4: ratio-controlled system prompts
  run_experiment.py     experiment orchestrator
  analysis.py           aggregate results → plots
  judges/
    deepseek_judge.py   DeepSeek API scorer (uses DEEPSEEK_KEY)
    local_metrics.py    refusal match, perplexity, lang-switch

data/
  prompts/              base instructions + hijack templates
  tokens/               mined glitch tokens per model
  results/              raw JSONL per experiment run

notebooks/              01_tokenizer_compare ... 04_analysis
reports/findings.md     running writeup
```

## Experiments

- **E1** tokenizer comparison (read-only)
- **E2** glitch-token mining (per model)
- **E3** instruction-hijacking with glitch tokens
- **E4** multilingual system-prompt ratio sweep (main)
- **E5** which language holds the critical instruction word — dominance test

See `plan` for full details.

## Setup

```bash
cd E:\AgentCompany\Projects\Tokeneffect
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
huggingface-cli login   # paste huggingface_hub_token from .env
# Accept Gemma 4 license on HF first for google/gemma-4-E4B-it
```

Env vars required in `.env`:

- `huggingface_hub_token` — read access
- `huggingface_hub_token_upload` — write access (for publishing results)
- `DEEPSEEK_KEY` — judge API

## Out of scope

No harmful-content AdvBench sweep; no fine-tuning; no closed models; 31B-dense / 27B-dense don't fit 12 GB.
