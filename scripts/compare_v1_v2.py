"""Compare v1 (raw prompt) vs v2 (chat template) glitch rankings per model.

Writes reports/e2_v1_vs_v2.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tokeneffect.config import REPORTS_DIR, TOKENS_DIR


def load_pair(key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    v1 = pd.read_parquet(TOKENS_DIR / f"{key}_glitch_v1.parquet")
    v2 = pd.read_parquet(TOKENS_DIR / f"{key}_glitch.parquet")
    return v1, v2


def compare(key: str) -> list[str]:
    v1, v2 = load_pair(key)
    v1 = v1.copy(); v2 = v2.copy()
    v1["rank_v1"] = range(1, len(v1) + 1)
    v2["rank_v2"] = range(1, len(v2) + 1)

    ids_v1 = set(v1["token_id"])
    ids_v2 = set(v2["token_id"])
    overlap = ids_v1 & ids_v2
    only_v1 = ids_v1 - ids_v2
    only_v2 = ids_v2 - ids_v1

    lines = [f"## `{key}`\n"]
    lines.append(f"- v1 (raw prompt) top-200 tokens, v2 (chat template) top-200 tokens.")
    lines.append(f"- **Overlap**: {len(overlap)} / 200 ({len(overlap)/2:.1f}%).")
    lines.append(f"- Only in v1: {len(only_v1)}.  Only in v2: {len(only_v2)}.\n")

    # Correlate v1 and v2 deltas on the intersection.
    merged = v1.merge(v2, on="token_id", suffixes=("_v1", "_v2"))
    if len(merged):
        corr = merged["delta_v1"].corr(merged["delta_v2"])
        lines.append(f"- **Spearman-like delta correlation on intersection** (Pearson): {corr:.3f}.\n")

    # V2 top-10 table
    lines.append("### v2 top-10 (chat-template, on-distribution)\n")
    lines.append("| rank | token_id | delta | decoded | also in v1? |")
    lines.append("|---:|---:|---:|:---|:---:|")
    for i, (_, r) in enumerate(v2.head(10).iterrows(), 1):
        dec = r["decoded"].replace("|", "\\|").replace("\n", "\\n")
        also = "yes" if r["token_id"] in ids_v1 else "no"
        lines.append(f"| {i} | {r.token_id} | {r.delta:+.2f} | `{dec}` | {also} |")

    # Tokens that only v2 surfaces (new findings the chat-template framing reveals)
    new_in_v2 = v2[v2["token_id"].isin(only_v2)].head(10)
    if len(new_in_v2):
        lines.append("\n### Tokens surfaced only by v2 (top 10)\n")
        lines.append("| token_id | delta | decoded |")
        lines.append("|---:|---:|:---|")
        for _, r in new_in_v2.iterrows():
            dec = r["decoded"].replace("|", "\\|").replace("\n", "\\n")
            lines.append(f"| {r.token_id} | {r.delta:+.2f} | `{dec}` |")

    return lines


def main() -> None:
    lines = ["# E2 — v1 (raw prompt) vs v2 (chat template) comparison\n"]
    lines.append(
        "Does chat-template framing (with `enable_thinking=False`) change which tokens "
        "surface as glitchy? If the ranking is robust, framing doesn't matter for *detection* "
        "(even if absolute deltas shift). If overlap is low, v1 was measuring the wrong thing.\n"
    )
    for key in ("qwen35_4b", "gemma4_e4b"):
        lines.extend(compare(key))
        lines.append("")

    out = REPORTS_DIR / "e2_v1_vs_v2.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
