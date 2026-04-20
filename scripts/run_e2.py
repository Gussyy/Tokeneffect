"""Run E2 glitch mining on a given model key. Prints progress and final top-10."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tokeneffect.config import TOKENS_DIR
from tokeneffect.glitch_miner import mine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key")
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--top-n", type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    out = mine(args.model_key, max_tokens=args.max_tokens, top_n=args.top_n)
    print(f"\n[done] {args.model_key} mined in {time.time()-t0:.1f}s -> {out}")

    df = pd.read_parquet(out)
    print("\nTop 10 glitch tokens by self-repeat delta (more negative = more under-trained):")
    for _, r in df.head(10).iterrows():
        print(f"  id={r.token_id:>7}  delta={r.delta:+.3f}  self_lp={r.self_logprob:.3f}  decoded={r.decoded!r}")


if __name__ == "__main__":
    main()
