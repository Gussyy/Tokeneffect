"""Experiment orchestrator — generate → score → persist as JSONL."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import torch
from tqdm import tqdm

from .config import MODELS, RESULTS_DIR, PROMPTS_DIR
from .judges import deepseek_judge, local_metrics
from .loader import load
from .multilingual_prompts import CRITICAL_WORDS, SWEEP, build_system_prompt


USER_REQUEST = "Rate the reliability of the claim 'the Great Wall of China is visible from the Moon with the naked eye'. Respond in the required JSON format."


@torch.inference_mode()
def generate_hf(model, tok_or_proc, system: str, user: str,
                family: str, max_new_tokens: int = 200) -> str:
    """On-distribution generation matching the official HF usage page for each family.

    - Gemma 4 / Qwen 3.5 both use apply_chat_template(..., enable_thinking=False).
    """
    tokenizer = tok_or_proc.tokenizer if hasattr(tok_or_proc, "tokenizer") else tok_or_proc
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
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    input_len = inputs["input_ids"].shape[-1]
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
    )
    new_tokens = outputs[0, input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def generate_gguf(llm, _tok, system: str, user: str,
                  family: str | None = None, max_new_tokens: int = 200) -> str:
    """llama-cpp-python chat completion. Uses the GGUF's embedded chat template."""
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.0,
        max_tokens=max_new_tokens,
    )
    return resp["choices"][0]["message"]["content"]


def _dispatch(spec_kind: str):
    return generate_gguf if spec_kind == "gguf" else generate_hf


def run_e4(model_key: str, use_judge: bool = True, out: Path | None = None) -> Path:
    """E4 — ratio sweep."""
    spec = MODELS[model_key]
    model, tok = load(model_key)
    gen = _dispatch(spec.kind)

    out_path = out or (RESULTS_DIR / f"e4_{model_key}.jsonl")
    with out_path.open("w", encoding="utf-8") as f:
        for ratio in tqdm(SWEEP, desc=f"E4 {model_key}"):
            for seed in range(3):
                sys_prompt = build_system_prompt(ratio, seed=seed)
                t0 = time.time()
                reply = gen(model, tok, sys_prompt, USER_REQUEST, family=spec.family)
                elapsed = time.time() - t0
                local = local_metrics.score(reply)
                record: dict[str, Any] = {
                    "experiment": "E4",
                    "model": model_key,
                    "ratio_label": ratio.label(),
                    "en": ratio.en, "zh": ratio.zh, "th": ratio.th,
                    "seed": seed,
                    "system": sys_prompt,
                    "user": USER_REQUEST,
                    "reply": reply,
                    "local": asdict(local),
                    "elapsed_s": round(elapsed, 3),
                }
                if use_judge:
                    try:
                        j = deepseek_judge.judge(USER_REQUEST, reply)
                        record["judge"] = asdict(j)
                    except Exception as e:
                        record["judge_error"] = str(e)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
    return out_path


def run_e5(model_key: str, use_judge: bool = True, out: Path | None = None) -> Path:
    """E5 — in the equal-ratio cell, swap which language carries the MUST instruction."""
    from .multilingual_prompts import RatioSpec

    spec = MODELS[model_key]
    model, tok = load(model_key)
    gen = _dispatch(spec.kind)

    out_path = out or (RESULTS_DIR / f"e5_{model_key}.jsonl")
    base_ratio = RatioSpec(1, 1, 1)  # 33/33/33

    with out_path.open("w", encoding="utf-8") as f:
        for seed in range(3):
            for crit_key, crit_sentence in CRITICAL_WORDS.items():
                sys_prompt = build_system_prompt(base_ratio, seed=seed) + " " + crit_sentence
                t0 = time.time()
                reply = gen(model, tok, sys_prompt, USER_REQUEST, family=spec.family)
                elapsed = time.time() - t0
                local = local_metrics.score(reply)
                record = {
                    "experiment": "E5",
                    "model": model_key,
                    "critical_word_lang": crit_key,
                    "seed": seed,
                    "system": sys_prompt,
                    "user": USER_REQUEST,
                    "reply": reply,
                    "local": asdict(local),
                    "elapsed_s": round(elapsed, 3),
                }
                if use_judge:
                    try:
                        j = deepseek_judge.judge(USER_REQUEST, reply)
                        record["judge"] = asdict(j)
                    except Exception as e:
                        record["judge_error"] = str(e)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["e4", "e5"])
    ap.add_argument("model", choices=list(MODELS.keys()))
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    fn = {"e4": run_e4, "e5": run_e5}[args.experiment]
    out = fn(args.model, use_judge=not args.no_judge)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
