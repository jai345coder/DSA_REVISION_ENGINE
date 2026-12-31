# Embedding Strategy Experiment: 128 vs 256 Tokens

**Date:** 2026-12-31  
**Project:** `D:\DSA_REVISION_ENGINE`  
**Script:** [analyze_embedding_strategy.py](file:///D:/DSA_REVISION_ENGINE/scripts/analyze_embedding_strategy.py)  
**Scope:** Standalone read-only experiment comparing `paraphrase-multilingual-MiniLM-L12-v2` at `max_seq_length = 128` and `max_seq_length = 256` on 45 representative candidate blocks. No production files, JSON files, or Qdrant collections were modified. No new models were downloaded, and the full 8,407 blocks were **not** embedded.

---

## 1. Executive Summary

- Under the current default limit (`max_seq_length = 128`), **7,353 / 8,407 candidate blocks (87.46%) are silently truncated**.
  - Hindi (`hi`): **97.65%** truncated (6,438 / 6,593)
  - Bengali (`bn`): **98.17%** truncated (107 / 109)
  - English (`en` + `en-US`): **47.39%** truncated (808 / 1,705)
- Raising `max_seq_length` from `128` to `256` removes **100% of single-block truncation** (global maximum length is **207 tokens**, leaving **49 tokens of headroom**).
- Truncation causes real embedding drift: across the 37 truncated sample blocks, cosine similarity between 128 and 256 drops to a mean of **0.9463**, median **0.9654**, and minimum **0.8217** (cosine distance **0.1783**). All 8 non-truncated control blocks (`<= 128` tokens) scored exactly **1.000000**.
- Cost of moving to `256` on CPU is modest: **1.19x median runtime** (**1.23x mean**), **identical peak process RAM** (`1179.45 MB`), and **identical embedding vector size** (`384` float32 dimensions).
- **Recommendation:** **Switch single-block embedding to `max_seq_length = 256`** for `paraphrase-multilingual-MiniLM-L12-v2`, while separately accounting for multi-block context windows and Bengali model support (see Sections 8 and 9).

---

## 2. Model Configuration

Read directly from the local HuggingFace cache (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):

| Setting | Value | Source |
| :--- | :--- | :--- |
| Model Name | `paraphrase-multilingual-MiniLM-L12-v2` | `backend/ingestion/semantic_boundary.py` |
| Local Snapshot | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` | Local HuggingFace cache |
| Architecture | `BertModel` (`model_type = bert`) | `config.json` |
| Transformer Size | 12 layers, 12 heads, hidden size 384, intermediate 1536 | `config.json` |
| Vocabulary Size | 250,037 | `config.json` |
| `max_position_embeddings` | **512** | `config.json` |
| `model_max_length` | **512** | `tokenizer_config.json` |
| Default `max_seq_length` | **128** | `sentence_bert_config.json` |
| `do_lower_case` | `false` (`sentence_bert_config.json`) / `true` (`tokenizer_config.json`) | Cached configs (see Limitations) |
| Pooling Strategy | Mean pooling (`pooling_mode_mean_tokens = true`, `cls = false`) | `1_Pooling/config.json` |
| Special Tokens | `<s>` (start), `</s>` (end), `<pad>`, `<unk>` | `tokenizer_config.json` |
| Listed Languages (`README.md`) | `en`: **Yes**, `hi`: **Yes**, `bn`: **No** | Cached `README.md` |
| Runtime Environment | PyTorch `2.14.1+cpu`, device `cpu`, `batch_size = 32`, 5 repeats | Experiment run |

In [semantic_boundary.py](file:///D:/DSA_REVISION_ENGINE/backend/ingestion/semantic_boundary.py), `load_embedding_model()` calls `SentenceTransformer(MODEL_NAME)` without overriding `model.max_seq_length`, so it inherits the default limit of **128 tokens** even though the underlying BERT model supports up to **512 position embeddings**.

---

## 3. Full Corpus Token Counts (Tokenization Only)

All 126 videos from `data/processed/processed_transcripts.json` were chunked with the existing `build_candidate_blocks()` function from [chunker.py](file:///D:/DSA_REVISION_ENGINE/backend/ingestion/chunker.py) (default `max_chars=500`, `max_gap=10`) and tokenized with the cached `tokenizer.json` with truncation disabled. **No full-corpus embeddings were generated.**

| Scope | Videos | Blocks | Min | Median | Mean | P95 | Max | Blocks > 128 | Blocks > 256 | Tokens / Char | `<unk>` Count |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All Languages** | **126** | **8,407** | **4** | **152.0** | **148.95** | **174** | **207** | **7,353 (87.46%)** | **0 (0.00%)** | — | **0** |
| English (`en` + `en-US`) | 23 | 1,705 | 11 | 128.0 | 126.98 | — | 167 | 808 (47.39%) | 0 (0.00%) | 0.263 | 0 |
| Hindi (`hi`) | 101 | 6,593 | 14 | 155.0 | 154.40 | — | 206 | 6,438 (97.65%) | 0 (0.00%) | 0.325 | 0 |
| Bengali (`bn`) | 2 | 109 | 4 | 165.0 | 163.48 | — | 207 | 107 (98.17%) | 0 (0.00%) | 0.335 | 0 |

**Key observation:** Because `build_candidate_blocks()` splits by character count (`max_chars=500`) instead of token count, Indic scripts suffer much higher truncation. Hindi uses **23.6% more tokens per character** than English (`0.325` vs `0.263`), and Bengali uses **27.4% more** (`0.335` vs `0.263`), causing almost every Hindi and Bengali block to exceed 128 tokens.

---

## 4. Experiment Design & 256-Token Truncation Verification

### Representative Sample Selection
- **45 total blocks** across **32 distinct videos** (15 English, 15 Hindi, 15 Bengali).
- Stratified across token lengths inside each language group, including:
  - **8 non-truncated control blocks** (`<= 128` tokens): 3 English (`11, 122, 128`), 3 Hindi (`14, 86, 128`), 2 Bengali (`4, 40`; Bengali only has 2 blocks `<= 128` in the entire corpus).
  - **37 truncated blocks** (`> 128` tokens): 12 English (`129–167`), 12 Hindi (`129–206`), 13 Bengali (`137–207`).
- Every block in the sample produced **0 `<unk>` tokens**.
- Identical text strings were encoded with `convert_to_numpy=True`, `normalize_embeddings=True`, `batch_size=32` (matching `semantic_boundary.py`).

### Direct Truncation Check (`model.tokenize`)

| Setting | Padded Batch Width | Actual Lengths `[min, max]` | Truncated Blocks | Total Dropped Tokens | Missing `</s>` at End | Length Mismatches |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| `max_seq_length = 128` | 128 | `[4, 128]` | **37 / 45** | **980** | 0 | 0 |
| `max_seq_length = 256` | **207** | `[4, 207]` | **0 / 45** | **0** | 0 | 0 |

### Full Corpus Verification for 256 Tokens
- Global maximum token length across all **8,407** candidate blocks: **207 tokens**.
- Blocks exceeding 256 tokens across the entire corpus: **0 / 8,407 (0.00%)**.
- Selected sample blocks truncated at 256: **0 / 45**.
- **Result:** `max_seq_length = 256` processes **100% of candidate blocks completely without truncation**, with 49 tokens of headroom.

---

## 5. Cosine Similarity Results (128 vs 256)

### Overall Comparison

| Group | Count | Mean | Median | Min | Max | Std Dev |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **All selected blocks** | 45 | 0.955809 | 0.982199 | 0.821741 | 1.000000 | 0.053909 |
| **Non-truncated controls (`<= 128`)** | 8 | **1.000000** | **1.000000** | **1.000000** | **1.000000** | **0.000000** |
| **Truncated blocks (`> 128`)** | 37 | **0.946254** | **0.965418** | **0.821741** | **0.999910** | 0.054993 |

- Every non-truncated control block matched to **6 decimal places (`1.000000`)**, confirming that differences are caused strictly by truncation.
- Strong negative correlation on truncated blocks:
  - Tokens dropped vs cosine similarity: **`r = -0.8251`**
  - Percentage of block dropped vs cosine similarity: **`r = -0.8238`**

### Similarity by Dropped Token Count

| Tokens Dropped at 128 | Count | Mean Sim | Median Sim | Min Sim | Max Sim |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0` (control) | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `1 – 15` | 13 | 0.9926 | 0.9931 | 0.9756 | 0.9999 |
| `16 – 30` | 9 | 0.9658 | 0.9631 | 0.9444 | 0.9907 |
| `31 – 50` | 12 | 0.9002 | 0.8971 | 0.8217 | 0.9844 |
| `> 50` | 3 | 0.8708 | 0.8689 | 0.8233 | 0.9201 |

### Impact on Pairwise Similarity Structure
Because `semantic_boundary.py` compares similarities **between** blocks, we checked how all **990 unique off-diagonal pairs** in the 45×45 similarity matrix shifted:
- Mean `|sim_128 - sim_256|`: **0.0497**
- Median shift: **0.0319**
- P95 shift: **0.1622**
- Max shift: **0.2654**

A P95 shift of **0.1622** (and up to **0.2654**) is large enough to affect similarity-based retrieval rankings and boundary-detection thresholds.

---

## 6. Language-Wise Results

| Language | Sample Size (Truncated) | All Mean (Min) | Truncated Mean | Truncated Median | Truncated Min | Avg Drop (Tokens) | Max Drop (Tokens) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **English** | 15 (12) | 0.9870 (0.8944) | 0.9837 | 0.9921 | 0.8944 | 10.0 | 39 |
| **Hindi** | 15 (12) | 0.9682 (0.8689) | 0.9603 | 0.9643 | 0.8689 | 29.8 | 78 |
| **Bengali** | 15 (13) | 0.9122 (0.8217) | 0.8987 | 0.8998 | 0.8217 | 38.7 | 79 |

### Largest Embedding Shifts (Top 5 Lowest Cosine Similarities)

| Language | Video ID | Block | Tokens | Dropped (%) | Cosine Sim | Cosine Dist |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| Bengali | `IxxlDYwMrZ8` | 31 | 166 | 38 (22.9%) | **0.821741** | **0.178259** |
| Bengali | `IxxlDYwMrZ8` | 58 | 207 | 79 (38.2%) | **0.823333** | **0.176667** |
| Bengali | `IxxlDYwMrZ8` | 43 | 171 | 43 (25.1%) | **0.838078** | **0.161922** |
| Bengali | `jDP1NkjVjWQ` | 8 | 174 | 46 (26.4%) | **0.863002** | **0.136998** |
| Hindi | `TIBZsd-Qlrg` | 77 | 206 | 78 (37.9%) | **0.868940** | **0.131060** |

The worst Hindi case (`TIBZsd-Qlrg`, block 77) loses an entire `if/else` code walkthrough at the tail of the block (`अगर एरे ऑफ़ n - 1 इज लेस दैन टारगेट... i = s - 1 = -1...`). The worst Bengali cases lose key loop logic and pointer updates (`স্লো ইজ ইকুয়াল টু স্লো ডট নেক্সট`, cycle entry-node definition `L1`).

---

## 7. Runtime & Memory Comparison

### Runtime (CPU, `batch_size = 32`, 5 Timed Repeats After Warmup)

| Metric | `max_seq_length = 128` | `max_seq_length = 256` | Ratio (256 / 128) |
| :--- | ---: | ---: | ---: |
| Individual runs (ms) | `[10882.9, 13410.5, 11606.9, 8987.7, 9393.5]` | `[13939.4, 16988.5, 11710.1, 10997.6, 12910.9]` | — |
| **Median runtime** (45 blocks) | **10,882.9 ms** | **12,910.9 ms** | **1.19x** |
| Mean runtime (45 blocks) | 10,856.3 ms | 13,309.3 ms | 1.23x |
| Median per block | 241.84 ms | 286.91 ms | 1.19x |
| Reverse-order check (1 run) | 8,906.3 ms | 13,245.2 ms | 1.49x |
| *Rough linear extrapolation (8,407 blocks, NOT run)* | *~2,033 s (33.9 min)* | *~2,412 s (40.2 min)* | *1.19x* |

Why is the slowdown much less than 2x or 4x? SentenceTransformers pads each batch to the **longest sequence in that batch** (capped by `max_seq_length`). At `256`, the actual padded width for this sample was **207 tokens**, not 256, and fixed overhead (tokenization, layer norms, linear layers) does not scale quadratically with length.

### Memory & Storage

| Metric | `max_seq_length = 128` | `max_seq_length = 256` | Difference |
| :--- | ---: | ---: | ---: |
| Process RAM before model load | 298.65 MB | 298.65 MB | — |
| Process RAM after model load | 914.41 MB (+615.76 MB) | 914.41 MB (+615.76 MB) | — |
| Process RSS after encode (`gc.collect`) | 357.98 MB | 370.98 MB | +13.00 MB |
| **Peak process RSS (Working Set)** | **1,179.45 MB** | **1,179.45 MB** | **0.00 MB** |
| Peak Python allocations (`tracemalloc`) | 0.234 MB | 0.312 MB | +0.078 MB |
| Output embedding tensor (45 × 384 float32) | 67.50 KB | 67.50 KB | **0.00 KB** |
| Projected raw vectors (8,407 × 384 float32) | ~12.31 MB | ~12.31 MB | **0.00 MB** |

Raising `max_seq_length` to `256` adds **zero** Qdrant vector storage cost and no measurable increase in peak process RAM.

---

## 8. Technical Limitations

1. **Sample size (45 blocks):** Intentionally limited to 30–50 blocks (no full 8,407-block embedding). Cosine similarity stats and CPU timings are representative but not exhaustive; CPU run-to-run variance was visible (e.g., `1.19x` median vs `1.49x` single reverse-order run).
2. **Bengali (`bn`) model coverage:** While the tokenizer produced `0` `<unk>` tokens across all 109 Bengali blocks, the cached model `README.md` does **not** list `bn` among its documented training languages (it lists `en` and `hi`). Fixing truncation does **not** guarantee high Bengali semantic retrieval quality; Bengali is only 2 of 126 videos (1.3% of blocks).
3. **Contextual 2-block windows in `semantic_boundary.py`:** `calculate_contextual_boundary_similarities(blocks, window_size=2)` concatenates two adjacent blocks together (`B1 + B2` vs `B3 + B4`). With a mean single block length of `148.95` tokens (max `207`), two concatenated blocks average **~296 tokens** (up to **~412 tokens**), which **still exceeds 256 tokens**. That function needs a separate check (for example, `max_seq_length = 512`, which matches `max_position_embeddings = 512`, or `window_size = 1`).
4. **No downstream retrieval/boundary quality benchmark:** This experiment measures representation drift between 128 and 256 tokens, not end-to-end RAG recall@k or topic-boundary F1 against human labels.
5. **Memory measurement caveat:** `tracemalloc` tracks only Python heap allocations, not C++/PyTorch tensor buffers. OS Working Set (`GetProcessMemoryInfo`) captures total process RAM, including PyTorch buffers, but peaked at the same value (`1,179.45 MB`) across both settings in the same process.
6. **Tokenizer casing config mismatch:** `sentence_bert_config.json` sets `do_lower_case: false` while `tokenizer_config.json` sets `do_lower_case: true`. Both 128 and 256 used the exact same loaded tokenizer, so the comparison is fair, though the mismatch is worth noting.
7. **Extrapolated full-corpus time:** The `33.9 min` vs `40.2 min` figures are simple linear projections from 45 blocks and may change with SentenceTransformers length-sorted batching, CPU thermal throttling, or GPU usage.

---

## 9. Final Recommendation

1. **Adopt `max_seq_length = 256` for single candidate block embeddings** using the existing `paraphrase-multilingual-MiniLM-L12-v2` model when updating the ingestion/embedding pipeline in a future step.
   - Completely eliminates truncation for all **8,407** candidate blocks (0% truncated vs **87.46%** currently), with **49 tokens of safety margin** above the 207-token maximum.
   - Prevents substantial semantic drift (cosine similarity drops as low as **0.8217** and pairwise shifts up to **0.2654** at 128).
   - Adds **0** vector storage cost, **0 MB** extra peak RAM, and only **~19% median** (**~23% mean**) extra CPU encoding time.
2. **Keep `max_seq_length` in mind for `calculate_contextual_boundary_similarities()`:** When evaluating 2-block concatenated windows (`window_size=2`), test `max_seq_length = 512` (within the model's `max_position_embeddings = 512`) or reduce `window_size` to `1` so paired blocks are not silently truncated at 256.
3. **Longer-term improvement (optional, separate task):** Because Hindi and Bengali generate 24–27% more tokens per character than English, future chunking changes should consider **token-based limits** rather than `max_chars=500`, and if Bengali search quality becomes a priority, evaluate Bengali-capable multilingual models separately.
4. **No model switch is required right now** to solve the truncation problem.
