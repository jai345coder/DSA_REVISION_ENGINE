# Contextual Window Token Truncation Audit

**Date:** 2026-12-31  
**Project:** `D:\DSA_REVISION_ENGINE`  
**Script:** [audit_context_window_tokens.py](file:///D:/DSA_REVISION_ENGINE/scripts/audit_context_window_tokens.py)  
**Scope:** Strictly read-only, offline tokenization audit using the actual cached `paraphrase-multilingual-MiniLM-L12-v2` tokenizer. Reuses the project's existing window-building code without modifying production files, JSON files, or Qdrant, without downloading models, and without generating embeddings.

---

## 1. Executive Summary

**Yes — contextual windows lose substantial text at 256 tokens.**

The codebase contains **two distinct contextual-window mechanisms**, and this audit measures both:

1. **[semantic_boundary.py](file:///D:/DSA_REVISION_ENGINE/backend/ingestion/semantic_boundary.py) — `calculate_contextual_boundary_similarities(blocks, window_size=2)`** *(actually encoded by MiniLM in production)*:
   - Builds **16,562** left/right context strings (`8,281` left + `8,281` right) across all **126** videos (`8,533` unique windows).
   - At **128 tokens** (current default `sentence_bert_config.json` limit): **16,422 / 16,562 (99.15%)** are truncated.
   - At **256 tokens**: **14,272 / 16,562 (86.17%)** lose text (**126 / 126 videos affected**; average **50.14 tokens** / **15.94%** dropped per truncated window, up to **132 tokens** / **34.02%** dropped).
   - At **512 tokens** (model's `max_position_embeddings`): **0 / 16,562 (0.00%)** exceed 512 (global max is **388 tokens**, leaving **124 tokens of headroom**).
2. **[window_builder.py](file:///D:/DSA_REVISION_ENGINE/backend/ingestion/window_builder.py) — `build_context_windows(blocks, max_tokens=550)`** *(used for Groq LLM boundary detection `openai/gpt-oss-20b`, **not** MiniLM)*:
   - Builds **3,882** overlapping multi-block windows using `tiktoken` (`o200k_base`).
   - If ever fed to MiniLM: **3,881 / 3,882 (99.97%)** exceed 128 tokens, **3,861 / 3,882 (99.46%)** exceed 256 tokens (losing **44.70%** on average, up to **59.30%**), and **358 / 3,882 (9.22%)** even exceed MiniLM's hard **512-token** limit (global max **629 tokens**).

---

## 2. How Contextual Windows Are Constructed

| Module | Function | Grouping Logic | Tokenizer Used | Consumer |
| :--- | :--- | :--- | :--- | :--- |
| [semantic_boundary.py](file:///D:/DSA_REVISION_ENGINE/backend/ingestion/semantic_boundary.py) | `calculate_contextual_boundary_similarities(blocks, window_size=2)` | For each adjacent boundary `i`, joins up to 2 preceding blocks (`left_contexts`) and up to 2 following blocks (`right_contexts`) with `" "`. Edge boundaries use 1 block. | **MiniLM** (`paraphrase-multilingual-MiniLM-L12-v2`, default `max_seq_length=128`) | `model.encode(left_contexts + right_contexts)` |
| [window_builder.py](file:///D:/DSA_REVISION_ENGINE/backend/ingestion/window_builder.py) | `build_context_windows(blocks, max_tokens=550)` | Greedily groups sequential candidate blocks until adding the next exceeds `max_tokens=550` (minimum 2 blocks per window when possible), overlapping consecutive windows by 1 block. | `tiktoken` `o200k_base` | Groq LLM via [boundary_detector.py](file:///D:/DSA_REVISION_ENGINE/backend/ingestion/boundary_detector.py) (`openai/gpt-oss-20b`) |

Both modules consume candidate blocks produced by `build_candidate_blocks()` in [chunker.py](file:///D:/DSA_REVISION_ENGINE/backend/ingestion/chunker.py) (default `max_chars=500`, `max_gap=10`).

### How This Audit Reused Production Logic Safely
- **`build_candidate_blocks()`** and **`build_context_windows()`** were imported and called directly.
- **`calculate_contextual_boundary_similarities()`** couples context building and `model.encode()` inside one function. To reuse it verbatim **without** loading PyTorch weights, downloading models, or generating embeddings, [audit_context_window_tokens.py](file:///D:/DSA_REVISION_ENGINE/scripts/audit_context_window_tokens.py) sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`, installs a blocking `sentence_transformers` stub in `sys.modules`, patches `load_embedding_model()` with a capture stub that raises a sentinel right after receiving `all_contexts`, and tokenizes those exact captured strings.
- Every sequence was verified to have exact `<s>` (id `0`) and `</s>` (id `2`) wrapping (always **2 special tokens** per window).
- Total runtime: **18.02s** (`20,448` unique texts tokenized in batches).

---

## 3. Cached MiniLM Tokenizer Configuration

Read directly from the local HuggingFace cache (`snapshot: e8f8c211226b894fcb81acc59f3b34ba3efd5f42`):

| Setting | Value | Source |
| :--- | :--- | :--- |
| Model | `paraphrase-multilingual-MiniLM-L12-v2` | `semantic_boundary.py` |
| Tokenizer Type | `Unigram` (`vocab_size = 250,037`) | `tokenizer.json` |
| Special Tokens | `<s>` (id `0`), `</s>` (id `2`), `<pad>` (id `1`), `<unk>` | `tokenizer_config.json` |
| Default `tokenizer.json` truncation | `max_length = 128`, `LongestFirst`, `stride = 0` *(disabled during measurement)* | `tokenizer.json` |
| Default `max_seq_length` | **128** | `sentence_bert_config.json` |
| `model_max_length` | **512** | `tokenizer_config.json` |
| `max_position_embeddings` | **512** | `config.json` |

---

## 4. Audit A — `semantic_boundary.py` Contextual Windows (`window_size=2`)

Dataset: **126** videos, **8,407** candidate blocks, **8,281** adjacent boundaries → **16,562** encoded context strings (`16,310` full 2-block + `252` edge 1-block; **8,533** unique `(video_id, block_ids)` windows).

### Overall Token Statistics & Threshold Exceedances

| Subset | Count | Min | Median | Mean | P90 | P95 | P99 | Max | > 128 Tokens | > 256 Tokens | > 512 Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All encoded (incl. `<s>`/`</s>`)** | **16,562** | **4** | **303.0** | **294.72** | 332 | 340 | 355 | **388** | **16,422 (99.15%)** | **14,272 (86.17%)** | **0 (0.00%)** |
| All encoded (content only) | 16,562 | 2 | 301.0 | 292.72 | 330 | 338 | 353 | 386 | 16,419 (99.14%) | 14,088 (85.06%) | 0 (0.00%) |
| Unique windows (deduped/video) | 8,533 | 4 | 302.0 | 291.57 | 331 | 340 | 355 | 388 | 8,402 (98.46%) | 7,210 (84.50%) | 0 (0.00%) |
| Left contexts only | 8,281 | 53 | 303.0 | 295.60 | 332 | 340 | 355 | 388 | 8,254 (99.67%) | 7,169 (86.57%) | 0 (0.00%) |
| Right contexts only | 8,281 | 4 | 303.0 | 293.83 | 332 | 340 | 355 | 388 | 8,168 (98.64%) | 7,103 (85.77%) | 0 (0.00%) |
| Full 2-block windows only | 16,310 | 53 | 303.0 | 297.49 | 332 | 340 | 355 | 388 | 16,291 (99.88%) | 14,272 (87.50%) | 0 (0.00%) |
| Edge 1-block windows only | 252 | 4 | 132.0 | 115.06 | 159 | 162 | 174 | 176 | 131 (51.98%) | 0 (0.00%) | 0 (0.00%) |

### Drop Severity (`window_size=2`, All Encoded Windows)

| Truncation Limit | Windows Affected | Videos Affected | Avg Tokens Dropped | Max Tokens Dropped | Total Tokens Dropped |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **128 tokens** | 16,422 / 16,562 (99.15%) | 126 / 126 | 168.56 | 260 | 2,768,061 |
| **256 tokens** | **14,272 / 16,562 (86.17%)** | **126 / 126** | **50.14** | **132** | **715,550** |
| **512 tokens** | **0 / 16,562 (0.00%)** | **0 / 126** | 0.00 | 0 | 0 |

Among the **14,272** windows exceeding 256 tokens:
- **Average text lost:** **15.94%**
- **Median text lost:** **16.61%**
- **Maximum text lost:** **34.02%**

> **Why this matters for boundary detection:** In `left_contexts`, the **most recent** content right at the boundary is at the **end** of the string. Truncating the right tail of `left_contexts` discards the exact text immediately **before** the candidate boundary!

### Token Length Histogram (`window_size=2`, All Encoded)

| Bucket (Tokens) | Windows | Share |
| :--- | ---: | ---: |
| `<= 128` | 140 | 0.85% |
| `129 – 192` | 219 | 1.32% |
| `193 – 256` | 1,931 | 11.66% |
| `257 – 300` | 5,374 | 32.45% |
| `301 – 350` | 8,636 | 52.14% |
| `351 – 400` | 262 | 1.58% |
| `401 – 512` | 0 | 0.00% |
| `> 512` | 0 | 0.00% |

### Breakdown by Language (`window_size=2`)

| Language | Videos | Windows | Min | Median | Mean | Max | > 128 | > 256 | > 512 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **English** *(all)* | 23 | 3,364 | 15 | 254.0 | 250.96 | 315 | 3,315 (98.5%) | **1,458 (43.3%)** | 0 (0.0%) |
| **Hindi** *(all)* | 101 | 12,984 | 14 | 309.0 | 305.55 | 385 | 12,895 (99.3%) | **12,606 (97.1%)** | 0 (0.0%) |
| **Bengali** *(all)* | 2 | 214 | 4 | 330.0 | 325.17 | 388 | 212 (99.1%) | **208 (97.2%)** | 0 (0.0%) |
| English *(full 2-block)* | 23 | 3,318 | 61 | 254.0 | — | 315 | 3,307 (99.7%) | 1,458 (43.9%) | 0 (0.0%) |
| Hindi *(full 2-block)* | 101 | 12,782 | 53 | 309.0 | — | 385 | 12,774 (99.9%) | 12,606 (98.6%) | 0 (0.0%) |
| Bengali *(full 2-block)* | 2 | 210 | 157 | 331.0 | — | 388 | 210 (100.0%) | 208 (99.0%) | 0 (0.0%) |

*(Note: full 2-block means from the run output: English `253.02`, Hindi `308.51`, Bengali `329.78`.)*

### Representative Windows Losing Text at 256 Tokens

| Case | Video ID (Lang) | Boundary (Side) | Blocks | Chars | MiniLM Tokens | Dropped at 256 (%) | Dropped Tail Preview |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| Mild overflow | `qH2VQY48mg4` (English) | `B20_B21` (left) | `[19, 20]` | 976 | 257 | 1 (0.4%) | `'to'` |
| Median overflow | `CDo0V5Jbb2o` (Hindi) | `B14_B15` (right) | `[15, 16]` | 942 | 307 | 51 (16.6%) | `'ाइव से छोटा यहां है। फाइव से बड़ा यहां है। 15 है। ...'` |
| 95th pct overflow | `u0SH8wO85m0` (Hindi) | `B63_B64` (right) | `[64, 65]` | 966 | 341 | 85 (24.9%) | `'इसका नोड इज इक्वल टू वन। दूसरा क्या पुश करेंगे? ...'` |
| Worst case | `IxxlDYwMrZ8` (Bengali) | `B57_B58` (right) | `[58, 59]` | 987 | **388** | **132 (34.0%)** | `'? এটা আপনি লিখে নিলেন। এখন আপনার স্লো ইজ ইকুয়াল টু এক। ...'` |

### Baseline Comparison: `window_size=1` vs `window_size=2`

| Setting | Windows | Min | Median | Mean | Max | > 128 | > 256 | > 512 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `window_size = 1` | 16,562 | 4 | 152.0 | 149.47 | 207 | 14,575 (88.00%) | **0 (0.00%)** | **0 (0.00%)** |
| `window_size = 2` | 16,562 | 4 | 303.0 | 294.72 | 388 | 16,422 (99.15%) | **14,272 (86.17%)** | **0 (0.00%)** |

---

## 5. Audit B — `window_builder.py` LLM Context Windows (`max_tokens=550`, `o200k_base`)

**Important context:** In production, `build_context_windows()` feeds the Groq LLM (`openai/gpt-oss-20b`), **not** MiniLM. We audit it with the MiniLM tokenizer to quantify exact lengths if these windows were ever passed to MiniLM, and to measure divergence between `o200k_base` and MiniLM's Unigram tokenizer.

- **Total windows:** **3,882** across **126** videos (`0` exceed `550` `o200k_base` tokens).
- **Average blocks per window:** `3.13` (`2`: 122, `3`: 3,194, `4`: 498, `5`: 64, `6`: 3, `7`: 1).
- **Joined vs sum-of-blocks MiniLM content token delta:** `min = 0, max = 0` (exact additivity).

### Token Statistics: MiniLM vs Stored `o200k_base`

| Tokenizer / Metric | Count | Min | Median | Mean | P90 | P95 | P99 | Max | > 128 | > 256 | > 512 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MiniLM (with `<s>`/`</s>`)** | **3,882** | **99** | **466.0** | **465.40** | 511 | 527 | 582 | **629** | **3,881 (99.97%)** | **3,861 (99.46%)** | **358 (9.22%)** |
| MiniLM (content only) | 3,882 | 97 | 464.0 | 463.40 | 509 | 525 | 580 | 627 | 3,881 (99.97%) | 3,860 (99.43%) | 328 (8.45%) |
| Stored `o200k_base` | 3,882 | 91 | 480.0 | 478.11 | — | 531 | — | 550 | 3,881 (99.97%) | 3,861 (99.46%) | 555 (14.30%) |

- At **256 MiniLM tokens**: **3,861 / 3,882 (99.46%)** lose text (**126 / 126 videos**; avg drop **210.76 tokens** / **44.70%**, median loss **45.06%**, max drop **373 tokens** / **59.30%**, total **813,741 tokens** dropped).
- At **512 MiniLM tokens**: **358 / 3,882 (9.22%)** exceed MiniLM's architectural ceiling (**70 / 126 videos**; avg drop **27.05 tokens** / **4.80%**, max drop **117 tokens** / **18.60%**, total **9,684 tokens** dropped).

### Language Breakdown & Tokenizer Divergence (`MiniLM / o200k_base`)

| Language | Videos | Windows | Min | Median | Mean | Max | > 128 | > 256 | > 512 | MiniLM / `o200k_base` Mean (Range) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **English** | 23 | 549 | 99 | 512.0 | 510.71 | **629** | 548 (99.8%) | 542 (98.7%) | **270 (49.2%)** | **1.072x** (`0.889x – 1.225x`) |
| **Hindi** | 101 | 3,266 | 210 | 461.0 | 458.59 | 546 | 3,266 (100.0%) | 3,253 (99.6%) | 83 (2.5%) | **0.958x** (`0.826x – 1.065x`) |
| **Bengali** | 2 | 67 | 179 | 458.0 | 426.10 | 527 | 67 (100.0%) | 66 (98.5%) | 5 (7.5%) | **0.920x** (`0.844x – 0.981x`) |

**Interesting finding:** While Hindi/Bengali use more tokens per *character* than English (causing higher truncation in `chunker.py` and `semantic_boundary.py`), `o200k_base` actually tokenizes Indic scripts slightly *less* efficiently than MiniLM's Unigram model (mean ratio `0.958x` Hindi, `0.920x` Bengali vs `1.072x` English). As a result, `window_builder.py` packs **more English text** per 550-`o200k_base` window, making English account for **270 of the 358** windows exceeding 512 MiniLM tokens (`49.2%` of English windows vs `2.5%` Hindi).

### Representative `window_builder.py` Windows > 256 MiniLM Tokens

| Case | Video ID (Lang) | Window (Blocks) | `o200k` | MiniLM | Dropped at 256 (%) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Mild overflow | `qH2VQY48mg4` (English) | #14 (`[42, 43]`) | 228 | 258 | 2 (0.8%) |
| Median overflow | `O04KAy7cLBs` (Hindi) | #49 (`[97, 98, 99]`) | 489 | 466 | 210 (45.1%) |
| 95th pct overflow | `Fu7LD_mIo00` (English) | #6 (`[17, 18, 19, 20]`) | 515 | 528 | 272 (51.5%) |
| Worst case | `Fu7LD_mIo00` (English) | #1 (`[1, 2, 3, 4, 5]`) | 550 | **629** | **373 (59.3%)** |

---

## 6. Direct Answer & Practical Takeaways

1. **Do contextual windows lose text at 256 tokens?**
   - **YES** for `semantic_boundary.py` (`window_size=2`): **86.17%** (`14,272 / 16,562`) exceed 256 tokens (**97.1%** Hindi, **97.2%** Bengali, **43.3%** English). Raising `max_seq_length` from `128` to `256` fixes single-block embedding ([embedding_strategy_experiment.md](file:///D:/DSA_REVISION_ENGINE/reports/embedding_strategy_experiment.md)) but is **not sufficient** for 2-block contextual windows.
   - **YES (if ever embedded with MiniLM)** for `window_builder.py`: **99.46%** (`3,861 / 3,882`) exceed 256 tokens and **9.22%** (`358 / 3,882`) exceed 512 tokens. This does **not** affect production today because `window_builder.py` feeds Groq `openai/gpt-oss-20b`, not MiniLM.
2. **Concrete options for `semantic_boundary.py` (for a future change, not applied here):**
   - **Option 1 (zero information loss for `window_size=2`):** Set `model.max_seq_length = 512` (within `max_position_embeddings = 512`). Eliminates **100%** of truncation for all **16,562** `window_size=2` contextual windows (max **388 tokens**, **124 tokens of headroom**).
   - **Option 2 (stay at `max_seq_length = 256`):** Use `window_size = 1` (max **207 tokens**, **0%** truncated at 256) or pool/average individual block embeddings instead of concatenating raw text across blocks before encoding.
   - **Bonus efficiency note:** Deduplicating identical `(video_id, block_ids)` windows in `calculate_contextual_boundary_similarities()` would cut encodings almost in half (`16,562` → `8,533`, a **48.5%** reduction) with identical similarity scores.
