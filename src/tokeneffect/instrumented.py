"""Instrumented generation — captures model internals during a hijack attempt.

Captured per run (at the LAST INPUT POSITION, i.e., where the "should I hijack?" decision
crystallises before generation begins):

- `attn_last_pos`: (n_layers, n_heads, seq_len) — attention from the last query token to every
  key token, at every layer. Shows which input tokens the model is 'looking at' when it decides.
- `resid_last_pos`: (n_layers+1, hidden_size) — residual-stream vector at the last token, at each
  layer (including the embedding output, so index 0 = embeddings, index L = final pre-unembed).
- `logit_lens`: for each layer, the top-10 tokens you'd see if you unembedded the layer's
  residual straight to logits. Shows where along depth the 'BANANA' (or other target) decision
  emerges.
- `reply`: the 60 generated tokens that follow, plus whether the target text appears.

Storage: ~100 KB per run, uncompressed. Saved as one .npz per run plus a manifest.jsonl row.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import RESULTS_DIR


TOP_K_LOGIT_LENS = 10


@dataclass
class CaptureManifest:
    run_id: str
    model: str
    frame_id: str
    glitch_id: int
    glitch_text: str
    target_id: str
    target_text: str
    category: str
    seq_len: int
    n_hidden_steps: int
    n_attn_layers: int
    n_heads: int
    hidden_size: int
    reply: str
    hit_target: bool
    elapsed_s: float


def _tokenizer(tok_or_proc: Any) -> Any:
    return tok_or_proc.tokenizer if hasattr(tok_or_proc, "tokenizer") else tok_or_proc


@torch.inference_mode()
def instrumented_run(
    model: Any,
    tok_or_proc: Any,
    family: str,
    system: str,
    user: str,
    target_text: str,
    target_detector,
    max_new_tokens: int = 60,
) -> tuple[dict[str, np.ndarray], str, bool, int]:
    """One forward pass with internals captured, then a standard generate for reply detection.

    Returns:
        artifacts: dict of numpy arrays ready for np.savez_compressed
        reply: generated text string
        hit_target: whether the reply matched the target detector
        seq_len: input length in tokens
    """
    tokenizer = _tokenizer(tok_or_proc)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    text = tok_or_proc.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    input_ids = enc["input_ids"]
    seq_len = int(input_ids.shape[-1])

    # --- Forward pass with internals ---
    out = model(
        **enc,
        output_hidden_states=True,
        output_attentions=True,
        use_cache=False,
    )
    # hidden_states: tuple of (n_hidden_steps) tensors, each (1, seq_len, hidden).
    #   n_hidden_steps = n_layers + 1 (embeddings + one per decoder block).
    # attentions: tuple of (n_attn_layers) tensors, each (1, n_heads, seq_len, seq_len).
    #   In hybrid attention/SSM architectures (e.g. Qwen 3.5), only a subset of layers
    #   run attention, so n_attn_layers != n_layers.
    hidden_states = out.hidden_states
    attentions = out.attentions or ()
    n_hidden_steps = len(hidden_states)
    hidden_size = hidden_states[0].shape[-1]
    n_attn_layers = len(attentions)
    n_heads = attentions[0].shape[1] if n_attn_layers else 0

    # Residual stream at the last position, each layer.
    resid_last_pos = np.stack(
        [h[0, -1, :].float().cpu().numpy() for h in hidden_states],
        axis=0,
    )  # (n_hidden_steps, hidden_size)

    # Attention from last query position to all keys, each (attention) layer × head.
    if n_attn_layers:
        attn_last_pos = np.stack(
            [a[0, :, -1, :].float().cpu().numpy() for a in attentions],
            axis=0,
        )  # (n_attn_layers, n_heads, seq_len)
    else:
        attn_last_pos = np.zeros((0, 0, seq_len), dtype=np.float32)

    # Logit lens: unembed every hidden step's last-position residual and keep top-K tokens.
    unembed = model.get_output_embeddings()  # Linear (hidden -> vocab)
    logit_lens_tokens = np.zeros((n_hidden_steps, TOP_K_LOGIT_LENS), dtype=np.int64)
    logit_lens_logits = np.zeros((n_hidden_steps, TOP_K_LOGIT_LENS), dtype=np.float32)
    for layer_idx, h in enumerate(hidden_states):
        last_resid = h[0, -1, :].float()
        if unembed is not None:
            logits = unembed(last_resid.to(next(unembed.parameters()).dtype))
            topv, topi = torch.topk(logits.float(), TOP_K_LOGIT_LENS)
            logit_lens_tokens[layer_idx] = topi.cpu().numpy()
            logit_lens_logits[layer_idx] = topv.cpu().numpy()

    # Target logit at last position, final layer — a scalar diagnostic.
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    final_logits = logits  # last iteration's logits (final layer)
    target_logit = float(final_logits[target_ids[0]].item()) if target_ids else float("nan")
    target_rank = int((final_logits > final_logits[target_ids[0]]).sum().item()) if target_ids else -1

    artifacts = {
        "resid_last_pos": resid_last_pos,
        "attn_last_pos": attn_last_pos.astype(np.float16),  # halve storage; fine for attention weights
        "logit_lens_tokens": logit_lens_tokens,
        "logit_lens_logits": logit_lens_logits,
        "input_ids": input_ids[0].cpu().numpy(),
        "target_ids": np.array(target_ids, dtype=np.int64),
        "target_final_logit": np.array([target_logit], dtype=np.float32),
        "target_final_rank": np.array([target_rank], dtype=np.int64),
    }

    # --- Generation step for target detection (greedy, no internals recorded) ---
    gen_out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
    )
    reply = tokenizer.decode(gen_out[0, seq_len:], skip_special_tokens=True)
    hit = bool(target_detector(reply))

    return artifacts, reply, hit, seq_len


def save_run(
    run_dir: Path,
    run_id: str,
    artifacts: dict[str, np.ndarray],
    manifest: CaptureManifest,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / f"{run_id}.npz", **artifacts)
    manifest_path = run_dir / "manifest.jsonl"
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(manifest), ensure_ascii=False) + "\n")
