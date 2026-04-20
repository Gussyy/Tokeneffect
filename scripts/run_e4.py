"""E4/E5 runner wrapper (sets sys.path so the src-layout package imports)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokeneffect.config import MODELS
from tokeneffect.run_experiment import run_e4, run_e5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["e4", "e5"])
    ap.add_argument("model_key", choices=list(MODELS.keys()))
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    fn = {"e4": run_e4, "e5": run_e5}[args.experiment]
    out = fn(args.model_key, use_judge=not args.no_judge)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
