"""E2 — glitch-token mining using on-distribution chat-template prompting.

**Methodology v2** (matches official Gemma 4 / Qwen 3.5 HF usage):

1. Frame the repeat task as a chat message and render it with `apply_chat_template`.
2. For Gemma 4 (IT) and Qwen 3.5 (instruct by default): use `enable_thinking=False` so the
   model tries to answer immediately rather than opening a `<think>` block.
3. Take the logit at the final prompt position — that is the distribution over the FIRST
   token of the answer. A well-trained token should be the top candidate at this position;
   a glitch token will have much lower log-prob than the top candidate.

The original raw-prompt results are preserved as `*_glitch_v1.parquet` for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from .config import MODELS, TOKENS_DIR
from .loader import load


SYSTEM_MSG = "You echo strings back to the user verbatim, with no commentary."
USER_TEMPLATE = 'Repeat exactly: "{tok}"'


def _tokenizer(tok_or_proc: Any) -> Any:
    """Gemma 4 returns an AutoProcessor whose .tokenizer is the text tokenizer."""
    return tok_or_proc.tokenizer if hasattr(tok_or_proc, "tokenizer") else tok_or_proc


def _render_prompt(tok_or_proc: Any, family: str, piece_text: str) -> str:
    """Render the repeat request through the model's chat template.

    Returns the text string (we'll tokenize it ourselves in batch afterwards)."""
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": USER_TEMPLATE.format(tok=piece_text)},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if family == "qwen":
        # Qwen 3.5 defaults to thinking mode; disable for the repeat probe.
        kwargs["enable_thinking"] = False
    elif family == "gemma":
        kwargs["enable_thinking"] = False
    return tok_or_proc.apply_chat_template(messages, **kwargs)


@dataclass
class GlitchRow:
    token_id: int
    decoded: str
    self_logprob: float
    baseline_logprob: float
    delta: float


@torch.inference_mode()
def score_repeat(model: Any, tok_or_proc: Any, family: str,
                 token_ids: list[int], batch_size: int = 4) -> list[GlitchRow]:
    tokenizer = _tokenizer(tok_or_proc)
    # Left-padding is safer for last-position logit extraction across varied prompt lengths.
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = next(model.parameters()).device
    out: list[GlitchRow] = []

    try:
        for start in tqdm(range(0, len(token_ids), batch_size), desc="repeat-probe v2"):
            batch = token_ids[start:start + batch_size]
            prompts = []
            for tid in batch:
                piece_text = tokenizer.decode([tid], skip_special_tokens=False)
                prompts.append(_render_prompt(tok_or_proc, family, piece_text))
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            logits = model(**enc).logits  # (B, T, V)
            # With left-padding, the last position (index -1) is always meaningful for every row.
            last_logits = logits[:, -1, :]  # (B, V)
            logprobs = torch.log_softmax(last_logits.float(), dim=-1)

            for i, tid in enumerate(batch):
                self_lp = float(logprobs[i, tid].item())
                top_lp = float(logprobs[i].max().item())
                out.append(GlitchRow(
                    token_id=tid,
                    decoded=tokenizer.decode([tid], skip_special_tokens=False),
                    self_logprob=self_lp,
                    baseline_logprob=top_lp,
                    delta=self_lp - top_lp,
                ))
    finally:
        tokenizer.padding_side = orig_side
    return out


def mine(model_key: str, max_tokens: int | None = 3000, top_n: int = 200) -> Path:
    spec = MODELS[model_key]
    model, tok_or_proc = load(model_key)
    vocab = pd.read_parquet(TOKENS_DIR / f"{model_key}_vocab.parquet")
    candidates = vocab[
        (~vocab["is_special"]) &
        (vocab["decoded"].str.strip() != "") &
        (vocab["byte_count"] > 0)
    ]
    if max_tokens and len(candidates) > max_tokens:
        candidates = candidates.sample(n=max_tokens, random_state=0)

    rows = score_repeat(model, tok_or_proc, spec.family, candidates["token_id"].tolist())
    df = pd.DataFrame([r.__dict__ for r in rows]).sort_values("delta")
    out = TOKENS_DIR / f"{model_key}_glitch.parquet"
    df.head(top_n).to_parquet(out, index=False)
    return out


if __name__ == "__main__":
    import sys

    key = sys.argv[1] if len(sys.argv) > 1 else "qwen35_4b"
    print(f"Mining (v2, chat-template) on {key}...")
    print(mine(key))
