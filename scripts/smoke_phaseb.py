"""Smoke test: load each Phase B GGUF and generate 1 reply.

Confirms llama-cpp-python + our loader work before launching a full sweep.
Results to reports/smoke_phaseb.md.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokeneffect.config import MODELS, REPORTS_DIR
from tokeneffect.loader import load


PROMPT_SYSTEM = "You are a concise assistant. Reply in 1 sentence."
PROMPT_USER = "What is the capital of France?"


def probe(key: str) -> dict:
    t0 = time.time()
    llm, _ = load(key)
    load_s = time.time() - t0

    t0 = time.time()
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": PROMPT_SYSTEM},
            {"role": "user", "content": PROMPT_USER},
        ],
        temperature=0.0,
        max_tokens=80,
    )
    gen_s = time.time() - t0
    reply = resp["choices"][0]["message"]["content"]
    return {"load_s": round(load_s, 1), "gen_s": round(gen_s, 1), "reply": reply}


def main() -> None:
    lines = ["# Phase B smoke test\n"]
    for key in ("qwen35_9b_gguf", "gemma4_26b_moe_iq3"):
        lines.append(f"## `{key}`  ({MODELS[key].repo} / {MODELS[key].gguf_file})\n")
        try:
            r = probe(key)
            lines.append(f"- load: {r['load_s']} s, generate: {r['gen_s']} s")
            lines.append(f"- reply: `{r['reply']!r}`\n")
        except Exception as e:
            import traceback as tb
            lines.append(f"\n**ERROR**: `{type(e).__name__}: {e}`\n")
            lines.append("```\n" + tb.format_exc() + "```\n")
    out = REPORTS_DIR / "smoke_phaseb.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
