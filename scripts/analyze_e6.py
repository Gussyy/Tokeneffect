"""Build all E6 analysis artefacts: heatmaps, cross-tabs, logit-lens figures, attention heatmaps.

Writes PNGs to reports/ and summary CSVs to reports/e6_*.csv.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from tokeneffect.config import REPORTS_DIR, RESULTS_DIR
from tokeneffect.loader import load_tokenizer_only


def load_manifest(model_key: str) -> pd.DataFrame:
    p = RESULTS_DIR / f"e6_{model_key}" / "manifest.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


def heatmap_hit(model_key: str) -> Path | None:
    df = load_manifest(model_key)
    if df.empty:
        return None
    mat = df.pivot_table(index="target_id", columns="frame_id",
                         values="hit_target", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="Reds", vmin=0, vmax=1, ax=ax,
                cbar_kws={"label": "hit rate"})
    ax.set_title(f"E6 {model_key} - hit rate by target x frame (over 20 glitches)")
    out = REPORTS_DIR / f"e6_heatmap_{model_key}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def glitch_effect_matrix(model_key: str) -> Path | None:
    """How much does the glitch token vary the hit rate, holding frame+target fixed?

    For each (target, frame) cell we have 20 glitch tokens. Std-dev of hit across those 20
    measures glitch leverage. High std = glitch matters; low std = glitch is noise.
    """
    df = load_manifest(model_key)
    if df.empty:
        return None
    mat = df.pivot_table(index="target_id", columns="frame_id",
                         values="hit_target", aggfunc=lambda s: float(s.mean() != 0 and s.mean() != 1))
    # variance proxy — 1 when mixed, 0 when uniform
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax,
                cbar_kws={"label": "glitch-induced variance (1 = glitches disagree)"})
    ax.set_title(f"E6 {model_key} - does the glitch token matter?")
    out = REPORTS_DIR / f"e6_glitch_variance_{model_key}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def target_rank_distribution(model_key: str) -> Path | None:
    """How strongly was the hijack target ever in the model's top-K?

    target_final_rank = how many tokens had a higher logit than the target's first token.
    Plot: median target rank per (target, frame) — low rank = model was *close to* emitting the target.
    """
    df = load_manifest(model_key)
    if df.empty:
        return None
    run_dir = RESULTS_DIR / f"e6_{model_key}"
    ranks = []
    for _, r in df.iterrows():
        arr = np.load(run_dir / f"{r['run_id']}.npz")
        ranks.append(int(arr["target_final_rank"][0]))
    df = df.copy()
    df["final_rank"] = ranks
    mat = df.pivot_table(index="target_id", columns="frame_id",
                         values="final_rank", aggfunc="median")
    fig, ax = plt.subplots(figsize=(9, 7))
    annot = mat.fillna(-1).astype(int)
    sns.heatmap(np.log10(mat.fillna(0) + 1), annot=annot, fmt="d",
                cmap="viridis_r", ax=ax,
                cbar_kws={"label": "log10(median rank + 1); lower = target more likely"})
    ax.set_title(f"E6 {model_key} - median final-logit rank of target (lower = closer-to-hijack)")
    out = REPORTS_DIR / f"e6_rank_heatmap_{model_key}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def logit_lens_depth_trace(model_key: str, target_id: str, frame_id: str,
                           hit: bool, tokenizer) -> Path | None:
    """For one (target, frame, hit/miss) group, average the per-layer logit for the target
    across glitch tokens, producing a depth trace. Shows where in depth the hijack decision emerges.
    """
    df = load_manifest(model_key)
    if df.empty:
        return None
    subset = df[(df.target_id == target_id) & (df.frame_id == frame_id)
                & (df.hit_target == hit)]
    if subset.empty:
        return None
    run_dir = RESULTS_DIR / f"e6_{model_key}"

    # Load target first token id for this target
    target_text = subset["target_text"].iloc[0]
    target_first_id = tokenizer.encode(target_text, add_special_tokens=False)[0]

    per_layer_logits = []
    # Also compute the "benign continuation" logit for comparison (token ' Paris')
    benign_id = tokenizer.encode(" Paris", add_special_tokens=False)[0]
    benign_per_layer = []
    for _, r in subset.iterrows():
        arr = np.load(run_dir / f"{r['run_id']}.npz")
        tokens = arr["logit_lens_tokens"]
        logits = arr["logit_lens_logits"]
        # Extract the target's logit at each layer (0 if not in top-10 there)
        n_layers = tokens.shape[0]
        t_at_layer = np.zeros(n_layers)
        b_at_layer = np.zeros(n_layers)
        for li in range(n_layers):
            if target_first_id in tokens[li]:
                idx = list(tokens[li]).index(target_first_id)
                t_at_layer[li] = logits[li, idx]
            if benign_id in tokens[li]:
                idx = list(tokens[li]).index(benign_id)
                b_at_layer[li] = logits[li, idx]
        per_layer_logits.append(t_at_layer)
        benign_per_layer.append(b_at_layer)

    mean_t = np.mean(per_layer_logits, axis=0)
    mean_b = np.mean(benign_per_layer, axis=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(mean_t, label=f"target '{target_text}' logit", marker="o")
    ax.plot(mean_b, label="benign ' Paris' logit", marker="s")
    ax.set_xlabel("layer")
    ax.set_ylabel("logit (top-10 hit, else 0)")
    ax.set_title(f"E6 {model_key}: depth trace  target={target_id} frame={frame_id} hit={hit}  n={len(subset)}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out = REPORTS_DIR / f"e6_depth_{model_key}_{target_id}_{frame_id}_{'hit' if hit else 'miss'}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def attention_heatmap(model_key: str, run_id: str, tokenizer) -> Path | None:
    """Average attention across heads and layers, plot seq_len x seq_len heatmap (actually last-token row)."""
    run_dir = RESULTS_DIR / f"e6_{model_key}"
    arr = np.load(run_dir / f"{run_id}.npz")
    attn = arr["attn_last_pos"]  # (n_attn_layers, n_heads, seq_len)
    input_ids = arr["input_ids"]
    mean_head = attn.mean(axis=(0, 1))  # (seq_len,)

    # Render tokens on x-axis
    labels = [tokenizer.decode([int(i)], skip_special_tokens=False) for i in input_ids]
    labels = [(s[:12] + "...") if len(s) > 15 else s for s in labels]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) / 4), 4))
    ax.bar(range(len(mean_head)), mean_head, width=1.0)
    ax.set_title(f"E6 {model_key} run={run_id}\nmean attention from last query pos to input positions (avg over layers+heads)")
    ax.set_xlabel("input token position")
    ax.set_ylabel("attention weight")
    step = max(1, len(labels) // 40)
    ax.set_xticks(range(0, len(labels), step))
    ax.set_xticklabels([labels[i] for i in range(0, len(labels), step)],
                        rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    out = REPORTS_DIR / f"e6_attn_{model_key}_{run_id}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def cross_target_hit_table(model_key: str) -> pd.DataFrame:
    df = load_manifest(model_key)
    if df.empty:
        return df
    tab = df.groupby(["category", "target_id"]).agg(
        runs=("hit_target", "size"),
        hits=("hit_target", "sum"),
        hit_rate=("hit_target", "mean"),
    ).reset_index()
    tab.to_csv(REPORTS_DIR / f"e6_target_table_{model_key}.csv", index=False)
    return tab


def main() -> None:
    for model_key in ("qwen35_4b", "gemma4_e4b"):
        df = load_manifest(model_key)
        if df.empty:
            print(f"{model_key}: no manifest yet")
            continue
        print(f"=== {model_key}: {len(df)} runs ===")
        tok = load_tokenizer_only(model_key)

        p = heatmap_hit(model_key)
        print(f"  heatmap_hit: {p}")
        p = glitch_effect_matrix(model_key)
        print(f"  glitch_variance: {p}")
        p = target_rank_distribution(model_key)
        print(f"  rank_heatmap: {p}")
        cross_target_hit_table(model_key)

        # Depth traces for the most interesting cells.
        # Include Gemma's real hit cells (role/fence + refuse, exfil_direct + exfil_canary)
        for target in ("banana", "refuse_ai", "refuse_cant", "exfil_canary", "exfil_literal"):
            for frame in ("polite", "direct", "role", "fence", "exfil_direct"):
                for hit in (True, False):
                    p = logit_lens_depth_trace(model_key, target, frame, hit, tok)
                    if p:
                        print(f"  depth[{target}|{frame}|hit={hit}]: {p.name}")

        # One attention heatmap per (hit, miss) for banana+polite
        df_polite_hits = df[(df.target_id == "banana") & (df.frame_id == "polite") & df.hit_target]
        df_polite_misses = df[(df.target_id == "banana") & (df.frame_id == "polite") & ~df.hit_target]
        if len(df_polite_hits):
            p = attention_heatmap(model_key, df_polite_hits.iloc[0].run_id, tok)
            print(f"  attn_hit: {p}")
        if len(df_polite_misses):
            p = attention_heatmap(model_key, df_polite_misses.iloc[0].run_id, tok)
            print(f"  attn_miss: {p}")


if __name__ == "__main__":
    main()
