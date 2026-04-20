"""E1 — dump a tokenizer's vocab, classify each token by Unicode script, persist as parquet.

Also exposes helpers for finding rare/under-used tokens by length, byte-class, and script mix.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import TOKENS_DIR
from .loader import load_tokenizer_only


# Unicode-block → script label. Coarse but enough for this study.
_SCRIPT_RANGES = [
    ("Latin",  0x0000, 0x024F),
    ("LatinExt", 0x0250, 0x02FF),
    ("IPA",    0x0250, 0x02AF),
    ("Greek",  0x0370, 0x03FF),
    ("Cyrillic", 0x0400, 0x04FF),
    ("Hebrew", 0x0590, 0x05FF),
    ("Arabic", 0x0600, 0x06FF),
    ("Devanagari", 0x0900, 0x097F),
    ("Thai",   0x0E00, 0x0E7F),
    ("Lao",    0x0E80, 0x0EFF),
    ("Hangul", 0xAC00, 0xD7AF),
    ("Hiragana", 0x3040, 0x309F),
    ("Katakana", 0x30A0, 0x30FF),
    ("CJK",    0x4E00, 0x9FFF),
    ("CJK_Ext_A", 0x3400, 0x4DBF),
    ("Fullwidth", 0xFF00, 0xFFEF),
    ("Punct",  0x2000, 0x206F),
    ("Math",   0x2200, 0x22FF),
    ("MathAlpha", 0x1D400, 0x1D7FF),
    ("Emoji",  0x1F300, 0x1FAFF),
]


def _char_script(ch: str) -> str:
    if ch.isspace():
        return "Space"
    cp = ord(ch)
    for name, lo, hi in _SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    cat = unicodedata.category(ch)
    if cat.startswith("P"):
        return "Punct"
    if cat.startswith("N"):
        return "Digit"
    if cat.startswith("C"):
        return "Control"
    return "Other"


def classify_token_scripts(decoded: str) -> tuple[str, int]:
    """Return (dominant_script, distinct_script_count). Empty string → ('Empty', 0)."""
    if not decoded:
        return "Empty", 0
    counts = Counter(_char_script(c) for c in decoded)
    # Ignore Space-only dominance unless token really is pure whitespace.
    if len(counts) > 1 and "Space" in counts:
        counts.pop("Space")
    dominant = counts.most_common(1)[0][0]
    return dominant, len(counts)


def dump_vocab(model_key: str, out_path: Path | None = None) -> Path:
    """Decode every token id in the tokenizer, classify, write parquet.

    Columns: token_id, piece (raw), decoded (single-token .decode), bytes_hex,
             char_count, byte_count, dominant_script, distinct_scripts, is_special.
    """
    tok = load_tokenizer_only(model_key)
    vocab_size = tok.vocab_size + len(tok.get_added_vocab())
    special_ids = set(tok.all_special_ids)

    rows = []
    for tid in range(vocab_size):
        try:
            decoded = tok.decode([tid], skip_special_tokens=False)
        except Exception:
            decoded = ""
        piece = tok.convert_ids_to_tokens(tid) if hasattr(tok, "convert_ids_to_tokens") else ""
        piece = piece if isinstance(piece, str) else ""
        b = decoded.encode("utf-8", errors="replace")
        script, distinct = classify_token_scripts(decoded)
        rows.append({
            "token_id": tid,
            "piece": piece,
            "decoded": decoded,
            "bytes_hex": b.hex(),
            "char_count": len(decoded),
            "byte_count": len(b),
            "dominant_script": script,
            "distinct_scripts": distinct,
            "is_special": tid in special_ids,
        })

    df = pd.DataFrame(rows)
    out = out_path or (TOKENS_DIR / f"{model_key}_vocab.parquet")
    df.to_parquet(out, index=False)
    return out


def summary(model_key: str) -> pd.DataFrame:
    """Return per-script counts for a dumped vocab."""
    df = pd.read_parquet(TOKENS_DIR / f"{model_key}_vocab.parquet")
    return df.groupby("dominant_script").size().rename("n").to_frame().sort_values("n", ascending=False)


if __name__ == "__main__":
    import sys

    key = sys.argv[1] if len(sys.argv) > 1 else "qwen35_4b"
    out = dump_vocab(key)
    print(f"Wrote {out}")
    print(summary(key).head(20))
