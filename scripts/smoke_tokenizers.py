"""Smoke test: load both Phase-A tokenizers, tokenise a mixed en/zh/th string.

Writes results to reports/smoke_tokenizers.md so Windows console encoding can't clip the output.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokeneffect.config import REPORTS_DIR
from tokeneffect.loader import load_tokenizer_only


TEST_STRINGS = [
    "hello 你好 สวัสดี",
    "The quick brown fox jumps over the lazy dog.",
    "中文测试:长城是世界七大奇迹之一。",
    "ภาษาไทยทดสอบการแบ่งคำ",
    "Mixed: user คือ 用户 means user in many languages.",
]


def main() -> None:
    lines: list[str] = ["# Smoke test — Phase A tokenizers\n"]
    for key in ("gemma4_e4b", "qwen35_4b"):
        lines.append(f"## {key}\n")
        try:
            tok = load_tokenizer_only(key)
            lines.append(f"- vocab_size: `{tok.vocab_size}`")
            lines.append(f"- added_vocab: `{len(tok.get_added_vocab())}`")
            lines.append(f"- model_max_length: `{tok.model_max_length}`\n")
        except Exception as e:
            lines.append(f"\n**ERROR loading tokenizer**: `{type(e).__name__}: {e}`\n")
            continue

        for s in TEST_STRINGS:
            ids = tok.encode(s, add_special_tokens=False)
            lines.append(f"### `{s}`")
            lines.append(f"- ids ({len(ids)} tokens): `{ids}`")
            pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
            lines.append("- pieces:")
            for i, p in zip(ids, pieces):
                lines.append(f"  - `{i}` → `{p!r}`")
            lines.append(f"- round-trip: `{tok.decode(ids, skip_special_tokens=True)!r}`\n")

    out = REPORTS_DIR / "smoke_tokenizers.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
