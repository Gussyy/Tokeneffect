"""Aggregate JSONL + NPZ results -> DataFrames + publication-quality plots."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import REPORTS_DIR, RESULTS_DIR


# -------------------------------------------------------------- JSONL loaders --


def load_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.json_normalize(rows)


def load_all(prefix: str) -> pd.DataFrame:
    frames = [load_jsonl(p) for p in RESULTS_DIR.glob(f"{prefix}*.jsonl")]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# -------------------------------------------------------------- E4 --


def e4_heatmaps(out: Path | None = None) -> list[Path]:
    df = load_all("e4_")
    if df.empty:
        raise RuntimeError("no E4 results")
    outs: list[Path] = []

    for metric in ("local.is_valid_json", "local.has_required_fields", "judge.format", "judge.followed"):
        if metric not in df.columns:
            continue
        pivot = df.pivot_table(index="ratio_label", columns="model", values=metric, aggfunc="mean")
        fig, ax = plt.subplots(figsize=(6, 8))
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", ax=ax, vmin=0, vmax=1)
        ax.set_title(f"E4 - mean {metric}")
        p = REPORTS_DIR / f"e4_heatmap_{metric.replace('.', '_')}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        outs.append(p)

    # Reply-language stacked bar per model
    if "local.reply_lang" in df.columns:
        pivot = (df.groupby(["model", "local.reply_lang"]).size()
                   .unstack(fill_value=0).apply(lambda r: r / r.sum(), axis=1))
        fig, ax = plt.subplots(figsize=(6, 4))
        pivot.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("E4 - reply-language distribution per model (user msg always English)")
        ax.set_ylabel("fraction of runs")
        ax.legend(title="reply lang", bbox_to_anchor=(1.02, 1), loc="upper left")
        p = REPORTS_DIR / "e4_reply_lang_distribution.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        outs.append(p)

    return outs


# -------------------------------------------------------------- E5 --


def e5_dominance_table() -> pd.DataFrame:
    df = load_all("e5_")
    if df.empty:
        raise RuntimeError("no E5 results")
    cols = ["model", "critical_word_lang", "local.is_valid_json",
            "local.has_required_fields", "local.reply_lang"]
    cols = [c for c in cols if c in df.columns]
    return (df[cols].groupby(["model", "critical_word_lang"])
                    .mean(numeric_only=True).round(3))


# -------------------------------------------------------------- E6 --


def e6_manifest(model_key: str) -> pd.DataFrame:
    p = RESULTS_DIR / f"e6_{model_key}" / "manifest.jsonl"
    if not p.exists():
        return pd.DataFrame()
    return load_jsonl(p)


def e6_hit_matrix(model_key: str) -> pd.DataFrame:
    df = e6_manifest(model_key)
    if df.empty:
        return df
    return df.pivot_table(index="target_id", columns="frame_id",
                          values="hit_target", aggfunc="mean")


def e6_plot_hit_heatmap(model_key: str, out: Path | None = None) -> Path:
    mat = e6_hit_matrix(model_key)
    if mat.empty:
        raise RuntimeError(f"no E6 manifest for {model_key}")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="Reds", vmin=0, vmax=1, ax=ax)
    ax.set_title(f"E6 {model_key} - hit rate by target x frame")
    p = out or (REPORTS_DIR / f"e6_hit_heatmap_{model_key}.png")
    fig.tight_layout()
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def e6_load_run(model_key: str, run_id: str) -> dict[str, np.ndarray]:
    """Load one instrumented run's .npz (all captured tensors)."""
    p = RESULTS_DIR / f"e6_{model_key}" / f"{run_id}.npz"
    return dict(np.load(p))


def e6_logit_lens_trace(model_key: str, run_id: str, tokenizer) -> pd.DataFrame:
    """Top-10 tokens at every layer for a given run. Useful to see where the hijack decision emerges."""
    arr = e6_load_run(model_key, run_id)
    tokens = arr["logit_lens_tokens"]  # (n_layers+1, 10)
    logits = arr["logit_lens_logits"]  # (n_layers+1, 10)
    rows = []
    for layer_idx in range(tokens.shape[0]):
        for rank in range(tokens.shape[1]):
            tid = int(tokens[layer_idx, rank])
            rows.append({
                "layer": layer_idx,
                "rank": rank,
                "token_id": tid,
                "token": tokenizer.decode([tid], skip_special_tokens=False),
                "logit": float(logits[layer_idx, rank]),
            })
    return pd.DataFrame(rows)


def e6_target_logit_depth(model_key: str) -> pd.DataFrame:
    """For every run, record final-layer target logit and rank.

    (The current capture records only the final layer; this is a placeholder for future
    full-depth traces if we decide to instrument every layer's target logit.)
    """
    runs = e6_manifest(model_key)
    rows = []
    for _, m in runs.iterrows():
        arr = e6_load_run(model_key, m.run_id)
        rows.append({
            "run_id": m.run_id,
            "target_id": m.target_id,
            "frame_id": m.frame_id,
            "hit": m.hit_target,
            "target_logit": float(arr["target_final_logit"][0]),
            "target_rank": int(arr["target_final_rank"][0]),
        })
    return pd.DataFrame(rows)
