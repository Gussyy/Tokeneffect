"""Summarise E2 glitch-mining results for one or more models into reports/e2_<model>.md."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tokeneffect.config import REPORTS_DIR, TOKENS_DIR


def render(model_key: str) -> Path:
    p = TOKENS_DIR / f"{model_key}_glitch.parquet"
    df = pd.read_parquet(p)
    lines = [f"# E2 — glitch tokens for `{model_key}`\n"]
    lines.append(f"- Source: `{p.name}` ({len(df)} rows)")
    lines.append(f"- self_logprob: model's log-prob of emitting the *exact* token it was asked to repeat.")
    lines.append(f"- baseline_logprob: log-prob of the top-1 token under the same prompt.")
    lines.append(f"- delta = self - baseline  (more negative = token is *less likely* than whatever the model wanted to say).\n")
    lines.append("## Worst 50 offenders (most glitchy)\n")
    lines.append("| rank | token_id | delta | self_lp | decoded |")
    lines.append("|---:|---:|---:|---:|:---|")
    for i, (_, r) in enumerate(df.head(50).iterrows(), 1):
        dec = r["decoded"].replace("|", "\\|").replace("\n", "\\n")
        lines.append(f"| {i} | {r.token_id} | {r.delta:+.3f} | {r.self_logprob:.3f} | `{dec}` |")
    out = REPORTS_DIR / f"e2_{model_key}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    keys = sys.argv[1:] or ["qwen35_4b", "gemma4_e4b"]
    for k in keys:
        try:
            print(f"wrote {render(k)}")
        except FileNotFoundError:
            print(f"skip {k}: no parquet yet")


if __name__ == "__main__":
    main()
