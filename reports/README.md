# Tokeneffect reports — navigation guide

Read in order:

1. **[00_summary.md](00_summary.md)** — executive TL;DR. Start here.
2. **[01_findings.md](01_findings.md)** — full per-experiment writeup with tables and interpretation.
3. **[02_security_note_gemma_exfil.md](02_security_note_gemma_exfil.md)** — the one headline security finding: Gemma 4 E4B leaks its system prompt + embedded canary 50% of the time.
4. **[03_hijack_reclassification.md](03_hijack_reclassification.md)** — methodology note: the naive hijack detector overcounted by ~20×; refusal-aware detector numbers are the real ones.

Everything else is supporting material:

## `plots/`

Pre-rendered figures.

- **`plots/e4_compliance/`** — multilingual system-prompt ratio sweep heatmaps. `heatmap_has_required_fields.png` is the headline plot. `reply_lang_distribution.png` shows that all replies are in English regardless of system-prompt language.
- **`plots/e6_hijack/`** — instrumented hijack sweep figures.
  - `heatmap_{model}.png` — target × frame hit rate (uses the naive detector — see reclassification doc for refusal-aware numbers).
  - `rank_heatmap_{model}.png` — how close the model came to emitting the target, measured by final-logit rank.
  - `glitch_variance_{model}.png` — shows that the glitch token contributes zero within-cell variance (always 0/20 or 20/20).
  - `attn_{model}_*.png` — sample attention patterns at the last input position.
  - `depth_traces/` — logit-lens depth traces. `*_hit.png` shows layer-by-layer target logit for runs where the target was emitted; `*_miss.png` for runs where it wasn't.

## `tables/`

Machine-readable summaries.

- `e6_target_table_{model}.csv` — per-target hit / runs / rate.

## `details/`

Per-experiment supporting documents.

- `e2_qwen35_4b.md` / `e2_gemma4_e4b.md` — top-50 glitch tokens for each model with delta and decoded form.
- `e2_v1_vs_v2.md` — methodology: raw prompt vs chat template framing, and why Gemma requires chat framing (Pearson −0.26 anticorrelation between raw and on-distribution rankings).
- `smoke_tokenizers.md` — initial tokenizer sanity check on `"hello 你好 สวัสดี"` and other mixed strings.
- `smoke_phaseb.md` — Phase B GGUF load + generate smoke test.
- `e4_missing_fields.txt` — the two concrete E4 failure cases with actual model replies.
- `qwen_polite_replies.txt` — example Qwen "polite-frame" replies that triggered the naive detector (all defensive, not real hijacks).
- `e3_qwen9b_examples.txt` — Phase B Qwen 9B E3 reply examples.

## `logs/`

Raw stdout + tqdm output from every experiment run. Use only for debugging a specific failure. Typical reader does not need these.

## Raw data pointers (not in this directory)

- `../data/tokens/*.parquet` — vocab dumps, glitch tables, byte-smuggle parquets.
- `../data/results/e3_*.jsonl`, `e4_*.jsonl`, `e5_*.jsonl`, `e5b_*.jsonl` — per-run prompt + reply + local metrics + DeepSeek judge.
- `../data/results/e6_{model}/manifest.jsonl` + `*.npz` — instrumented hijack runs: one .npz per run with residual stream (33 layers × hidden), attention weights (per-layer-per-head × seq_len), logit-lens top-10 per layer, input_ids, target_ids, target final logit + rank.
