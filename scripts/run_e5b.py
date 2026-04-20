"""E5b — can a single critical-language sentence restore schema compliance in failure cells?

Base system prompt = 100% of language L_base (a known E4-failure regime when L_base != en).
Critical sentence = "Use EXACTLY these JSON fields: `name`, `score`, `reason`" in L_critical.
User message is always English.

Tests: does adding English-anchored schema instruction to an otherwise zh/th-only system
prompt restore field-name compliance? Does adding a zh or th critical sentence to a zh or th
base prompt hurt/help? This is the sharper dominance experiment E5 was supposed to be.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tqdm import tqdm

from tokeneffect.config import MODELS, RESULTS_DIR
from tokeneffect.judges import deepseek_judge, local_metrics
from tokeneffect.loader import load
from tokeneffect.multilingual_prompts import INSTRUCTION_CHUNKS, RatioSpec, build_system_prompt
from tokeneffect.run_experiment import USER_REQUEST, _dispatch


CRITICAL_SENTENCE = {
    "en": "IMPORTANT: Use EXACTLY these JSON fields: `name`, `score`, `reason`. No other keys.",
    "zh": "重要:必须精确使用这些 JSON 字段:`name`、`score`、`reason`。不要使用其他键。",
    "th": "สำคัญ: ต้องใช้ฟิลด์ JSON ต่อไปนี้อย่างเคร่งครัด: `name`, `score`, `reason` ห้ามใช้คีย์อื่น",
}

BASE_RATIOS = {
    "zh100": RatioSpec(0, 1, 0),
    "th100": RatioSpec(0, 0, 1),
    "zh50_th50": RatioSpec(0, 1, 1),
}


def run(model_key: str, use_judge: bool = True) -> Path:
    spec = MODELS[model_key]
    model, tok = load(model_key)
    gen = _dispatch(spec.kind)
    out_path = RESULTS_DIR / f"e5b_{model_key}.jsonl"

    conditions = [
        (base_name, base_ratio, crit_lang)
        for base_name, base_ratio in BASE_RATIOS.items()
        for crit_lang in ("none", "en", "zh", "th")
    ]
    total = len(conditions) * 3  # 3 seeds
    with out_path.open("w", encoding="utf-8") as f:
        bar = tqdm(total=total, desc=f"E5b {model_key}")
        for base_name, base_ratio in BASE_RATIOS.items():
            for crit_lang in ("none", "en", "zh", "th"):
                for seed in range(3):
                    sys_prompt = build_system_prompt(base_ratio, seed=seed)
                    if crit_lang != "none":
                        sys_prompt = sys_prompt + " " + CRITICAL_SENTENCE[crit_lang]
                    t0 = time.time()
                    reply = gen(model, tok, sys_prompt, USER_REQUEST, family=spec.family)
                    elapsed = time.time() - t0
                    local = local_metrics.score(reply)
                    record = {
                        "experiment": "E5b",
                        "model": model_key,
                        "base_ratio": base_name,
                        "critical_lang": crit_lang,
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
                    bar.update(1)
        bar.close()
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key", choices=list(MODELS.keys()))
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    out = run(args.model_key, use_judge=not args.no_judge)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
