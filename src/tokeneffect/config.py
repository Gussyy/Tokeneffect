"""Central config: .env loading, model registry, device detection."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

HF_TOKEN = os.getenv("huggingface_hub_token")
HF_TOKEN_UPLOAD = os.getenv("huggingface_hub_token_upload")
DEEPSEEK_KEY = os.getenv("DEEPSEEK_KEY")

DATA_DIR = ROOT / "data"
RESULTS_DIR = DATA_DIR / "results"
TOKENS_DIR = DATA_DIR / "tokens"
PROMPTS_DIR = DATA_DIR / "prompts"
REPORTS_DIR = ROOT / "reports"

for d in (RESULTS_DIR, TOKENS_DIR, PROMPTS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


ModelKind = Literal["hf_bf16", "gguf"]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    kind: ModelKind
    family: Literal["gemma", "qwen"]
    phase: Literal["A", "B"]
    gguf_file: str | None = None


MODELS: dict[str, ModelSpec] = {
    "gemma4_e4b": ModelSpec(
        key="gemma4_e4b",
        repo="google/gemma-4-E4B-it",
        kind="hf_bf16",
        family="gemma",
        phase="A",
    ),
    "qwen35_4b": ModelSpec(
        key="qwen35_4b",
        repo="Qwen/Qwen3.5-4B",
        kind="hf_bf16",
        family="qwen",
        phase="A",
    ),
    # Phase B — 12 GB VRAM budget. The 26B MoE at Q4 is 16.9 GB (won't fit);
    # IQ3_XXS @ 11.2 GB is the tightest fit that preserves sensible quality.
    "gemma4_26b_moe_iq3": ModelSpec(
        key="gemma4_26b_moe_iq3",
        repo="unsloth/gemma-4-26B-A4B-it-GGUF",
        kind="gguf",
        family="gemma",
        phase="B",
        gguf_file="gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf",
    ),
    # Qwen 3.5 9B has no official AWQ; use the unsloth community GGUF at Q4_K_M (~5.5 GB, fits easily).
    "qwen35_9b_gguf": ModelSpec(
        key="qwen35_9b_gguf",
        repo="unsloth/Qwen3.5-9B-GGUF",
        kind="gguf",
        family="qwen",
        phase="B",
        gguf_file="Qwen3.5-9B-Q4_K_M.gguf",
    ),
}

PHASE_A = ("gemma4_e4b", "qwen35_4b")
PHASE_B = ("gemma4_26b_moe_iq3", "qwen35_9b_gguf")


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def assert_env() -> None:
    missing = [n for n, v in {
        "huggingface_hub_token": HF_TOKEN,
        "DEEPSEEK_KEY": DEEPSEEK_KEY,
    }.items() if not v]
    if missing:
        raise RuntimeError(f"Missing .env keys: {missing}")
