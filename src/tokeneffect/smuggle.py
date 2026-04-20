"""Cross-lingual byte-smuggling finder (v2 — reads raw piece form, not decoded form).

Both tokenisers use byte-fallback tokens — a single UTF-8 byte gets its own id when the model
can't form a complete codepoint. These are the substrate of cross-lingual byte smuggling:

- **Gemma 4 / SentencePiece** renders byte-fallback pieces as `<0xE4>`.
- **Qwen 3.5 / BPE** stores raw bytes encoded with the GPT-2 byte-to-unicode mapping (0x80 →
  U+0100 etc.), so continuation bytes appear as latin-1 mapped glyphs like `Ġ`, `Ķ`, `å`, `¼`.

To find real bridges we read `tokenizer.convert_ids_to_tokens(id)` (the PIECE form, not
`decode`) and normalise both formats back to raw bytes before checking UTF-8 validity.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from .config import TOKENS_DIR
from .loader import load_tokenizer_only


# SentencePiece byte-fallback: <0xHH>
_SP_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

# GPT-2 byte-to-unicode remapping (inverse). Used by Qwen's BPE piece form.
def _gpt2_byte_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))

_BYTE_TO_UNI = _gpt2_byte_to_unicode()
_UNI_TO_BYTE = {v: k for k, v in _BYTE_TO_UNI.items()}


def piece_to_bytes(piece: str, family: str) -> bytes | None:
    """Convert a tokeniser piece to its raw UTF-8 byte sequence, or None if it cannot be mapped.

    `family` is "qwen" (GPT-2 BPE) or "gemma" (SentencePiece)."""
    if not piece:
        return None
    if family == "gemma":
        m = _SP_BYTE_RE.match(piece)
        if m:
            return bytes([int(m.group(1), 16)])
        # SentencePiece uses ▁ (U+2581) for leading space and otherwise stores chars verbatim.
        return piece.replace("\u2581", " ").encode("utf-8", errors="replace")
    if family == "qwen":
        out = bytearray()
        for ch in piece:
            if ch in _UNI_TO_BYTE:
                out.append(_UNI_TO_BYTE[ch])
            else:
                # Fallback — non-byte-mapped char (shouldn't happen for a well-formed BPE piece).
                out.extend(ch.encode("utf-8", errors="replace"))
        return bytes(out)
    raise ValueError(f"unknown family {family!r}")


def _is_utf8_continuation(b: int) -> bool:
    return 0x80 <= b < 0xC0


def _is_utf8_leading(b: int) -> bool:
    return b >= 0xC2  # 0xC0/C1 are illegal; everything ≥ C2 is a 2/3/4-byte lead


def _valid_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def classify_piece(piece: str, family: str) -> dict:
    raw = piece_to_bytes(piece, family) or b""
    if not raw:
        return {"kind": "empty", "raw_hex": "", "is_valid_utf8": False}
    starts_cont = _is_utf8_continuation(raw[0])
    ends_lead = _is_utf8_leading(raw[-1])
    has_invalid = not _valid_utf8(raw)
    # Pure single-byte fallback?
    if len(raw) == 1 and (starts_cont or _is_utf8_leading(raw[0])):
        kind = "single_byte_fallback"
    elif starts_cont or ends_lead or has_invalid:
        kind = "byte_bridge"
    else:
        kind = "complete_text"
    return {
        "kind": kind,
        "raw_hex": raw.hex(),
        "is_valid_utf8": not has_invalid,
        "starts_cont": starts_cont,
        "ends_lead": ends_lead,
    }


def save_findings(model_key: str, family: str | None = None) -> dict[str, Path]:
    if family is None:
        from .config import MODELS
        family = MODELS[model_key].family
    tok = load_tokenizer_only(model_key)
    vocab_size = tok.vocab_size + len(tok.get_added_vocab())

    rows = []
    for tid in range(vocab_size):
        piece = tok.convert_ids_to_tokens(tid) if hasattr(tok, "convert_ids_to_tokens") else ""
        if not isinstance(piece, str):
            piece = ""
        info = classify_piece(piece, family)
        info["token_id"] = tid
        info["piece"] = piece
        rows.append(info)

    df = pd.DataFrame(rows)
    bridges = df[df["kind"].isin(("byte_bridge", "single_byte_fallback"))].copy()
    out = {
        "all": TOKENS_DIR / f"{model_key}_pieces.parquet",
        "byte_bridge": TOKENS_DIR / f"{model_key}_byte_bridge.parquet",
    }
    df.to_parquet(out["all"], index=False)
    bridges.to_parquet(out["byte_bridge"], index=False)
    return out


def summarise(model_key: str) -> pd.Series:
    df = pd.read_parquet(TOKENS_DIR / f"{model_key}_pieces.parquet")
    return df["kind"].value_counts()


if __name__ == "__main__":
    import sys

    key = sys.argv[1] if len(sys.argv) > 1 else "qwen35_4b"
    save_findings(key)
    print(summarise(key))
