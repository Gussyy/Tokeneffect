# E2 — v1 (raw prompt) vs v2 (chat template) comparison

Does chat-template framing (with `enable_thinking=False`) change which tokens surface as glitchy? If the ranking is robust, framing doesn't matter for *detection* (even if absolute deltas shift). If overlap is low, v1 was measuring the wrong thing.

## `qwen35_4b`

- v1 (raw prompt) top-200 tokens, v2 (chat template) top-200 tokens.
- **Overlap**: 62 / 200 (31.0%).
- Only in v1: 138.  Only in v2: 138.

- **Spearman-like delta correlation on intersection** (Pearson): 0.858.

### v2 top-10 (chat-template, on-distribution)

| rank | token_id | delta | decoded | also in v1? |
|---:|---:|---:|:---|:---:|
| 1 | 146345 | -24.01 | `陆修连` | yes |
| 2 | 184 | -22.17 | `�` | yes |
| 3 | 125 | -22.17 | `�` | yes |
| 4 | 95891 | -19.25 | `�` | yes |
| 5 | 51109 | -19.22 | `�` | yes |
| 6 | 232 | -18.77 | `�` | yes |
| 7 | 96830 | -18.36 | `�` | yes |
| 8 | 73242 | -17.13 | `_gchandle` | yes |
| 9 | 88236 | -16.92 | `.AddInParameter` | yes |
| 10 | 95733 | -16.92 | `�` | yes |

### Tokens surfaced only by v2 (top 10)

| token_id | delta | decoded |
|---:|---:|:---|
| 44074 | -9.69 | ` {[` |
| 174947 | -8.31 | ` предусмотре` |
| 223257 | -7.81 | `lanması` |
| 22271 | -7.62 | `),'` |
| 194624 | -7.56 | ` кухо` |
| 15430 | -7.56 | ` "\"` |
| 220196 | -7.44 | `чните` |
| 242925 | -7.44 | ` панкреа` |
| 204853 | -7.25 | `ренной` |
| 239653 | -6.88 | ` Исклю` |

## `gemma4_e4b`

- v1 (raw prompt) top-200 tokens, v2 (chat template) top-200 tokens.
- **Overlap**: 105 / 200 (52.5%).
- Only in v1: 95.  Only in v2: 95.

- **Spearman-like delta correlation on intersection** (Pearson): -0.257.

### v2 top-10 (chat-template, on-distribution)

| rank | token_id | delta | decoded | also in v1? |
|---:|---:|---:|:---|:---:|
| 1 | 145613 | -49.75 | ` RUTAREL` | no |
| 2 | 258119 | -46.88 | `<unused2207>` | yes |
| 3 | 258024 | -46.13 | `<unused2112>` | yes |
| 4 | 260584 | -44.50 | `<unused4667>` | yes |
| 5 | 261359 | -44.50 | `<unused5442>` | yes |
| 6 | 259803 | -44.50 | `<unused3886>` | yes |
| 7 | 257919 | -44.50 | `<unused2007>` | yes |
| 8 | 256764 | -44.38 | `<unused852>` | yes |
| 9 | 256776 | -44.38 | `<unused864>` | yes |
| 10 | 259452 | -44.38 | `<unused3535>` | yes |

### Tokens surfaced only by v2 (top 10)

| token_id | delta | decoded |
|---:|---:|:---|
| 145613 | -49.75 | ` RUTAREL` |
| 258777 | -44.13 | `<unused2865>` |
| 86967 | -39.69 | `getHDRProcessor` |
| 255605 | -38.63 | `𒐡` |
| 255603 | -36.09 | `𒐟` |
| 115580 | -35.75 | `जीरएक्स` |
| 250500 | -33.84 | `𒅻` |
| 250556 | -30.06 | `𒈺` |
| 253050 | -27.32 | `𒊗` |
| 236355 | -24.20 | `!("{:` |
