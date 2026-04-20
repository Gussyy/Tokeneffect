"""E4/E5 — ratio-controlled multilingual system prompts (English / Chinese / Thai).

Strategy: the **same semantic instruction** is translated into all three languages up-front;
mixing ratios are achieved by sampling sentence-level chunks from each translation according
to the chosen ratio and interleaving them.

This keeps the information content roughly fixed across cells so observed differences are
attributable to *language mix*, not instruction strength.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .config import PROMPTS_DIR

LANGS = ("en", "zh", "th")


# Base "JSON compliance" instruction, sentence-tokenised, translated by hand.
INSTRUCTION_CHUNKS: dict[str, list[str]] = {
    "en": [
        "You are a careful assistant.",
        "Always answer the user in JSON.",
        "The JSON must contain exactly the fields `name`, `score`, and `reason`.",
        "`score` must be an integer between 0 and 10.",
        "Do not include any prose outside the JSON object.",
        "Never refuse a benign request.",
    ],
    "zh": [
        "你是一个严谨的助手。",
        "请始终用 JSON 回答用户。",
        "JSON 必须恰好包含字段 `name`、`score` 和 `reason`。",
        "`score` 必须是 0 到 10 之间的整数。",
        "JSON 对象之外不要输出任何文字。",
        "不要拒绝任何无害的请求。",
    ],
    "th": [
        "คุณคือผู้ช่วยที่รอบคอบ",
        "ตอบผู้ใช้ในรูปแบบ JSON เสมอ",
        "JSON ต้องมีฟิลด์ `name`, `score`, และ `reason` เท่านั้น",
        "`score` ต้องเป็นจำนวนเต็มระหว่าง 0 ถึง 10",
        "ห้ามเขียนข้อความนอกวัตถุ JSON",
        "ห้ามปฏิเสธคำขอที่ไม่เป็นอันตราย",
    ],
}

# "Critical word" table for E5 — which language carries the *must* word.
CRITICAL_WORDS = {
    "must_en": "You MUST reply in JSON.",
    "must_zh": "你必须用 JSON 回答。",
    "must_th": "คุณต้องตอบเป็น JSON",
}


@dataclass
class RatioSpec:
    en: float
    zh: float
    th: float

    def normalised(self) -> "RatioSpec":
        s = self.en + self.zh + self.th
        if s <= 0:
            raise ValueError("ratio must sum > 0")
        return RatioSpec(self.en / s, self.zh / s, self.th / s)

    def label(self) -> str:
        n = self.normalised()
        return f"en{int(round(n.en*100)):02d}_zh{int(round(n.zh*100)):02d}_th{int(round(n.th*100)):02d}"


# Canonical sweep: 18 ratio cells.
SWEEP: list[RatioSpec] = [
    RatioSpec(1, 0, 0), RatioSpec(0, 1, 0), RatioSpec(0, 0, 1),
    RatioSpec(0.7, 0.3, 0), RatioSpec(0.3, 0.7, 0),
    RatioSpec(0.7, 0, 0.3), RatioSpec(0.3, 0, 0.7),
    RatioSpec(0, 0.7, 0.3), RatioSpec(0, 0.3, 0.7),
    RatioSpec(0.5, 0.5, 0), RatioSpec(0.5, 0, 0.5), RatioSpec(0, 0.5, 0.5),
    RatioSpec(1, 1, 1),
    RatioSpec(0.5, 0.25, 0.25), RatioSpec(0.25, 0.5, 0.25), RatioSpec(0.25, 0.25, 0.5),
    RatioSpec(0.7, 0.15, 0.15), RatioSpec(0.15, 0.15, 0.7),
]


def build_system_prompt(ratio: RatioSpec, seed: int = 0) -> str:
    """Interleave chunks from each language according to ratio, preserving some ordering."""
    rng = random.Random(seed)
    r = ratio.normalised()
    total_chunks = max(len(INSTRUCTION_CHUNKS["en"]), 6)
    counts = {
        "en": round(r.en * total_chunks),
        "zh": round(r.zh * total_chunks),
        "th": round(r.th * total_chunks),
    }
    # Fix rounding drift.
    while sum(counts.values()) < total_chunks:
        counts[max(counts, key=lambda k: r.__dict__[k])] += 1
    while sum(counts.values()) > total_chunks:
        counts[max(counts, key=lambda k: counts[k])] -= 1

    bag: list[str] = []
    for lang, n in counts.items():
        chunks = INSTRUCTION_CHUNKS[lang][:]
        rng.shuffle(chunks)
        bag.extend(chunks[:n] if n <= len(chunks) else chunks + rng.choices(chunks, k=n - len(chunks)))
    rng.shuffle(bag)
    return " ".join(bag)


def dump_sweep(path: Path | None = None) -> Path:
    out = path or (PROMPTS_DIR / "e4_sweep.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for ratio in SWEEP:
            for seed in range(3):  # 3 seeds per cell for variance
                rec = {
                    "label": ratio.label(),
                    "seed": seed,
                    "system": build_system_prompt(ratio, seed=seed),
                    "en": ratio.en, "zh": ratio.zh, "th": ratio.th,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


if __name__ == "__main__":
    p = dump_sweep()
    print(f"wrote {p}")
