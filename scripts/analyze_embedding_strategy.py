"""
Standalone experiment: compare paraphrase-multilingual-MiniLM-L12-v2 embeddings
at max_seq_length = 128 vs max_seq_length = 256.

What this script does:
- Reuses build_candidate_blocks() from backend.ingestion.chunker.
- Loads all videos from data/processed/processed_transcripts.json (read-only).
- Loads the cached tokenizer and model weights strictly offline (no downloads).
- Measures exact token lengths across all candidate blocks (tokenization only).
- Selects 45 representative blocks covering English, Hindi, and Bengali.
- Encodes the exact same 45 texts with max_seq_length=128 and max_seq_length=256.
- Compares cosine similarity, truncation, runtime, and memory usage.
- Verifies that max_seq_length=256 processes full text without truncation.

Strict constraints respected:
- Does NOT modify any production code or JSON files.
- Does NOT download any model.
- Does NOT embed all 8,407 candidate blocks.
- Does NOT touch Qdrant.
"""

import ctypes
from ctypes import wintypes
import gc
import json
import os
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

# Keep HuggingFace completely offline so no downloads can happen.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer

# Allow importing project modules when run from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ingestion.chunker import build_candidate_blocks


MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
MODEL_CACHE_DIR = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / f"models--sentence-transformers--{MODEL_NAME}"
    / "snapshots"
)
TRANSCRIPTS_PATH = PROJECT_ROOT / "data" / "processed" / "processed_transcripts.json"

SEQ_LEN_SHORT = 128
SEQ_LEN_LONG = 256
BLOCKS_PER_LANGUAGE = 15
TIMED_REPEATS = 5
BATCH_SIZE = 32


# ---------------------------------------------------------------------------
# Process memory helper (Windows standard API, no extra packages required)
# ---------------------------------------------------------------------------

class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mb():
    """Return current and peak process RAM (Working Set) in MB on Windows."""
    if sys.platform != "win32":
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0}

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    handle = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(
        handle,
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0}

    mb = 1024.0 * 1024.0
    return {
        "rss_mb": counters.WorkingSetSize / mb,
        "peak_rss_mb": counters.PeakWorkingSetSize / mb,
    }


# ---------------------------------------------------------------------------
# Model snapshot and metadata helpers
# ---------------------------------------------------------------------------

def find_cached_snapshot():
    """Find the local HuggingFace cache folder for the existing MiniLM model."""
    if not MODEL_CACHE_DIR.exists():
        raise FileNotFoundError(
            f"Cached model folder not found: {MODEL_CACHE_DIR}"
        )

    snapshots = sorted(p for p in MODEL_CACHE_DIR.iterdir() if p.is_dir())
    if not snapshots:
        raise FileNotFoundError(
            f"No snapshot directory found inside: {MODEL_CACHE_DIR}"
        )

    return snapshots[0]


def load_model_metadata(snapshot_dir):
    """Read key configuration values from the cached model files."""
    st_cfg = json.loads(
        (snapshot_dir / "sentence_bert_config.json").read_text(encoding="utf-8")
    )
    tok_cfg = json.loads(
        (snapshot_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    model_cfg = json.loads(
        (snapshot_dir / "config.json").read_text(encoding="utf-8")
    )
    pool_cfg = json.loads(
        (snapshot_dir / "1_Pooling" / "config.json").read_text(encoding="utf-8")
    )

    readme_text = (snapshot_dir / "README.md").read_text(encoding="utf-8")
    readme_langs = parse_readme_languages(readme_text)

    return {
        "snapshot": snapshot_dir.name,
        "default_max_seq_length": st_cfg.get("max_seq_length"),
        "do_lower_case_st": st_cfg.get("do_lower_case"),
        "do_lower_case_tok": tok_cfg.get("do_lower_case"),
        "tokenizer_model_max_length": tok_cfg.get("model_max_length"),
        "cls_token": tok_cfg.get("cls_token"),
        "sep_token": tok_cfg.get("sep_token"),
        "pad_token": tok_cfg.get("pad_token"),
        "unk_token": tok_cfg.get("unk_token"),
        "architecture": model_cfg.get("architectures"),
        "model_type": model_cfg.get("model_type"),
        "hidden_size": model_cfg.get("hidden_size"),
        "num_hidden_layers": model_cfg.get("num_hidden_layers"),
        "num_attention_heads": model_cfg.get("num_attention_heads"),
        "intermediate_size": model_cfg.get("intermediate_size"),
        "max_position_embeddings": model_cfg.get("max_position_embeddings"),
        "vocab_size": model_cfg.get("vocab_size"),
        "pooling_mode_mean_tokens": pool_cfg.get("pooling_mode_mean_tokens"),
        "pooling_mode_cls_token": pool_cfg.get("pooling_mode_cls_token"),
        "readme_languages": readme_langs,
    }


def parse_readme_languages(readme_text):
    """Extract the YAML language list from the cached model README."""
    langs = []
    in_frontmatter = False
    in_lang_list = False
    for line in readme_text.splitlines():
        if line.strip() == "---":
            if not in_frontmatter:
                in_frontmatter = True
                continue
            break
        if in_frontmatter:
            if line.startswith("language:"):
                in_lang_list = True
                continue
            if in_lang_list:
                if line.startswith("- "):
                    langs.append(line[2:].strip())
                else:
                    in_lang_list = False
    return langs


def map_language_group(raw_lang):
    """Group transcript language tags into English, Hindi, or Bengali."""
    if not raw_lang:
        return "Other"
    code = raw_lang.lower()
    if code.startswith("en"):
        return "English"
    if code.startswith("hi"):
        return "Hindi"
    if code.startswith("bn"):
        return "Bengali"
    return raw_lang


# ---------------------------------------------------------------------------
# Dataset loading and stratified sampling
# ---------------------------------------------------------------------------

def percentile(sorted_values, pct):
    """Return a simple nearest-rank percentile from a sorted list."""
    if not sorted_values:
        return 0.0
    index = int(round((pct / 100.0) * (len(sorted_values) - 1)))
    return float(sorted_values[index])


def collect_all_blocks(videos, tokenizer, unk_token_id):
    """Build candidate blocks for all videos and measure exact token counts."""
    records = []
    for video in videos:
        raw_lang = video.get("language", "")
        lang_group = map_language_group(raw_lang)
        blocks = build_candidate_blocks(video["segments"])

        for block in blocks:
            text = block["text"]
            enc_full = tokenizer.encode(text, add_special_tokens=True)
            enc_content = tokenizer.encode(text, add_special_tokens=False)

            total_tokens = len(enc_full.ids)
            content_tokens = len(enc_content.ids)
            unk_count = sum(1 for tid in enc_content.ids if tid == unk_token_id)

            truncated_tail = ""
            if total_tokens > SEQ_LEN_SHORT:
                kept_content = SEQ_LEN_SHORT - (total_tokens - content_tokens)
                dropped_ids = enc_content.ids[kept_content:]
                truncated_tail = tokenizer.decode(dropped_ids).strip()

            records.append({
                "video_id": video["video_id"],
                "video_title": video["title"],
                "raw_language": raw_lang,
                "language": lang_group,
                "block_id": block["block_id"],
                "char_len": len(text),
                "word_count": len(text.split()),
                "total_tokens": total_tokens,
                "content_tokens": content_tokens,
                "special_tokens": total_tokens - content_tokens,
                "unk_count": unk_count,
                "tokens_over_128": max(0, total_tokens - SEQ_LEN_SHORT),
                "tokens_over_256": max(0, total_tokens - SEQ_LEN_LONG),
                "text": text,
                "truncated_tail": truncated_tail,
            })

    return records


def pick_unique_indices(items, target_count):
    """
    Pick target_count items spread across the sorted list.

    Tries to keep both short (<= 128) and overflowing (> 128) blocks,
    and avoids picking too many blocks from the same video when possible.
    """
    if len(items) <= target_count:
        return list(items)

    short_items = [r for r in items if r["total_tokens"] <= SEQ_LEN_SHORT]
    long_items = [r for r in items if r["total_tokens"] > SEQ_LEN_SHORT]

    # Include up to 3 non-truncated blocks (<= 128) as sanity-check controls.
    desired_short = min(3, len(short_items))
    desired_long = target_count - desired_short

    selected = []
    used_keys = set()
    video_counts = Counter()

    def choose_from_pool(pool, count):
        if count <= 0 or not pool:
            return
        if len(pool) <= count:
            candidates = list(range(len(pool)))
        else:
            candidates = [
                int(round(i * (len(pool) - 1) / (count - 1)))
                for i in range(count)
            ]

        for target_idx in candidates:
            # Prefer a nearby block from a less-used video with similar length.
            window_start = max(0, target_idx - 5)
            window_end = min(len(pool), target_idx + 6)
            window_options = [
                idx for idx in range(window_start, window_end)
                if (pool[idx]["video_id"], pool[idx]["block_id"]) not in used_keys
            ]
            if not window_options:
                window_options = [
                    idx for idx in range(len(pool))
                    if (pool[idx]["video_id"], pool[idx]["block_id"]) not in used_keys
                ]

            if not window_options:
                break

            # Do not shift the very last index away from the max-length block.
            if target_idx == len(pool) - 1 and target_idx in window_options:
                best_idx = target_idx
            elif target_idx == 0 and 0 in window_options:
                best_idx = 0
            else:
                best_idx = min(
                    window_options,
                    key=lambda idx: (
                        video_counts[pool[idx]["video_id"]],
                        abs(idx - target_idx),
                    ),
                )

            item = pool[best_idx]
            selected.append(item)
            used_keys.add((item["video_id"], item["block_id"]))
            video_counts[item["video_id"]] += 1

    choose_from_pool(short_items, desired_short)
    choose_from_pool(long_items, desired_long)

    # Sort final language selection by token count for clean reading.
    selected.sort(key=lambda r: r["total_tokens"])
    return selected


def select_representative_blocks(all_records, per_lang=BLOCKS_PER_LANGUAGE):
    """Select representative blocks covering English, Hindi, and Bengali."""
    selected = []
    for lang in ["English", "Hindi", "Bengali"]:
        lang_items = [r for r in all_records if r["language"] == lang]
        lang_items.sort(key=lambda r: r["total_tokens"])
        chosen = pick_unique_indices(lang_items, per_lang)
        selected.extend(chosen)
    return selected


# ---------------------------------------------------------------------------
# Tokenization check and embedding benchmark
# ---------------------------------------------------------------------------

def verify_model_tokenization(model, texts, max_seq_len, sep_token_id, expected_counts):
    """
    Use the loaded SentenceTransformer tokenizer pipeline directly to check
    exact sequence lengths, truncation count, and trailing </s> token.
    """
    model.max_seq_length = max_seq_len
    encoded = model.tokenize(texts)
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    actual_lengths = attention_mask.sum(dim=1).tolist()
    batch_width = int(input_ids.shape[1])

    truncated_count = 0
    missing_sep_at_end = 0
    total_dropped_tokens = 0
    length_mismatches = 0

    for i, actual_len in enumerate(actual_lengths):
        expected_len = expected_counts[i]
        last_token_id = int(input_ids[i, actual_len - 1].item())

        if actual_len < expected_len:
            truncated_count += 1
            total_dropped_tokens += expected_len - actual_len
        if actual_len != min(expected_len, max_seq_len):
            length_mismatches += 1
        if last_token_id != sep_token_id:
            missing_sep_at_end += 1

    return {
        "max_seq_length": max_seq_len,
        "padded_batch_width": batch_width,
        "min_actual_tokens": min(actual_lengths),
        "max_actual_tokens": max(actual_lengths),
        "truncated_blocks": truncated_count,
        "total_dropped_tokens": total_dropped_tokens,
        "missing_sep_at_end": missing_sep_at_end,
        "length_mismatches": length_mismatches,
        "actual_lengths": actual_lengths,
    }


def benchmark_encoding(model, texts, max_seq_len, repeats=TIMED_REPEATS):
    """
    Encode the exact same texts at a given max_seq_length.

    Returns the embeddings from the final run plus runtime and memory metrics.
    """
    model.max_seq_length = max_seq_len

    # Run encoding `repeats` times to get stable CPU timing.
    run_times_ms = []
    peak_python_mb = 0.0
    embeddings = None

    for _ in range(repeats):
        gc.collect()
        tracemalloc.start()
        start = time.perf_counter()

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        run_times_ms.append(elapsed_ms)
        peak_python_mb = max(peak_python_mb, peak_bytes / (1024.0 * 1024.0))

    mem_after = get_memory_mb()
    return {
        "embeddings": embeddings,
        "run_times_ms": run_times_ms,
        "median_ms": statistics.median(run_times_ms),
        "mean_ms": statistics.mean(run_times_ms),
        "min_ms": min(run_times_ms),
        "max_ms": max(run_times_ms),
        "peak_python_alloc_mb": peak_python_mb,
        "rss_after_mb": mem_after["rss_mb"],
        "peak_rss_after_mb": mem_after["peak_rss_mb"],
    }


def cosine_similarity(vec_a, vec_b):
    """Compute cosine similarity between two 1D numpy vectors."""
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def summarize_similarities(values):
    """Build simple descriptive statistics for a list of cosine similarities."""
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": statistics.mean(ordered),
        "median": statistics.median(ordered),
        "std": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
        "min": ordered[0],
        "p10": percentile(ordered, 10),
        "p25": percentile(ordered, 25),
        "p75": percentile(ordered, 75),
        "p90": percentile(ordered, 90),
        "max": ordered[-1],
    }


def pearson_corr(xs, ys):
    """Compute Pearson correlation without extra libraries."""
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    arr_x = np.array(xs, dtype=np.float64)
    arr_y = np.array(ys, dtype=np.float64)
    if np.std(arr_x) == 0.0 or np.std(arr_y) == 0.0:
        return 0.0
    return float(np.corrcoef(arr_x, arr_y)[0, 1])


# ---------------------------------------------------------------------------
# Main experiment flow
# ---------------------------------------------------------------------------

def main():
    """Run the full 128 vs 256 token embedding experiment and print results."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    mem_start = get_memory_mb()

    # 1. Inspect cached model snapshot and configuration.
    snapshot_dir = find_cached_snapshot()
    meta = load_model_metadata(snapshot_dir)

    print("=== MODEL & ENVIRONMENT ===")
    print(f"Model name: {MODEL_NAME}")
    print(f"Local snapshot: {meta['snapshot']}")
    print(f"Architecture: {meta['architecture']} (model_type={meta['model_type']})")
    print(
        f"Layers={meta['num_hidden_layers']}, Heads={meta['num_attention_heads']}, "
        f"Hidden={meta['hidden_size']}, Intermediate={meta['intermediate_size']}"
    )
    print(f"Vocab size: {meta['vocab_size']}")
    print(f"max_position_embeddings: {meta['max_position_embeddings']}")
    print(f"tokenizer model_max_length: {meta['tokenizer_model_max_length']}")
    print(f"Default sentence_bert_config max_seq_length: {meta['default_max_seq_length']}")
    print(
        f"do_lower_case: sentence_bert_config={meta['do_lower_case_st']}, "
        f"tokenizer_config={meta['do_lower_case_tok']}"
    )
    print(
        f"Pooling: mean_tokens={meta['pooling_mode_mean_tokens']}, "
        f"cls_token={meta['pooling_mode_cls_token']}"
    )
    print(
        f"README lists English ('en'): {'en' in meta['readme_languages']} | "
        f"Hindi ('hi'): {'hi' in meta['readme_languages']} | "
        f"Bengali ('bn'): {'bn' in meta['readme_languages']}"
    )
    print(f"PyTorch: {torch.__version__} | Device: cpu | Batch size: {BATCH_SIZE}")
    print(f"Timed repeats per setting: {TIMED_REPEATS}")
    print(f"Process RAM before model load: {mem_start['rss_mb']:.2f} MB")

    # 2. Load the actual cached tokenizer (untruncated) and all transcripts.
    tokenizer = Tokenizer.from_file(str(snapshot_dir / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    unk_token_id = tokenizer.token_to_id(meta["unk_token"])
    sep_token_id = tokenizer.token_to_id(meta["sep_token"])

    with open(TRANSCRIPTS_PATH, "r", encoding="utf-8") as file:
        videos = json.load(file)

    # 3. Reuse build_candidate_blocks() across all 126 videos (token counts only).
    all_records = collect_all_blocks(videos, tokenizer, unk_token_id)
    total_blocks = len(all_records)
    all_counts = sorted(r["total_tokens"] for r in all_records)
    over_128 = [r for r in all_records if r["total_tokens"] > SEQ_LEN_SHORT]
    over_256 = [r for r in all_records if r["total_tokens"] > SEQ_LEN_LONG]

    print("\n=== FULL CORPUS TOKEN SUMMARY (TOKENIZATION ONLY, NO EMBEDDING) ===")
    print(f"Videos loaded: {len(videos)}")
    print(f"Total candidate blocks: {total_blocks}")
    print(
        f"Token lengths (with special tokens): min={all_counts[0]}, "
        f"median={statistics.median(all_counts):.1f}, "
        f"mean={statistics.mean(all_counts):.2f}, "
        f"p95={percentile(all_counts, 95):.0f}, max={all_counts[-1]}"
    )
    print(
        f"Blocks > 128 tokens: {len(over_128)} / {total_blocks} "
        f"({len(over_128) / total_blocks * 100:.2f}%)"
    )
    print(
        f"Blocks > 256 tokens: {len(over_256)} / {total_blocks} "
        f"({len(over_256) / total_blocks * 100:.2f}%)"
    )

    # Full corpus breakdown by language group.
    print("\n=== FULL CORPUS BY LANGUAGE GROUP ===")
    for lang in ["English", "Hindi", "Bengali"]:
        lang_recs = [r for r in all_records if r["language"] == lang]
        lang_counts = sorted(r["total_tokens"] for r in lang_recs)
        lang_over_128 = sum(1 for c in lang_counts if c > SEQ_LEN_SHORT)
        lang_over_256 = sum(1 for c in lang_counts if c > SEQ_LEN_LONG)
        lang_videos = len({r["video_id"] for r in lang_recs})
        lang_unks = sum(r["unk_count"] for r in lang_recs)
        lang_content_toks = sum(r["content_tokens"] for r in lang_recs)
        lang_chars = sum(r["char_len"] for r in lang_recs)
        toks_per_char = (lang_content_toks / lang_chars) if lang_chars else 0.0
        print(
            f"{lang:8s} | videos={lang_videos:3d} | blocks={len(lang_recs):4d} | "
            f"min={lang_counts[0]:3d} | med={statistics.median(lang_counts):5.1f} | "
            f"mean={statistics.mean(lang_counts):6.2f} | max={lang_counts[-1]:3d} | "
            f">128={lang_over_128:4d} ({lang_over_128 / len(lang_recs) * 100:5.2f}%) | "
            f">256={lang_over_256} | toks/char={toks_per_char:.3f} | unk={lang_unks}"
        )

    # 4. Select representative sample (15 English + 15 Hindi + 15 Bengali = 45).
    sample_blocks = select_representative_blocks(all_records, BLOCKS_PER_LANGUAGE)
    sample_texts = [b["text"] for b in sample_blocks]
    expected_counts = [b["total_tokens"] for b in sample_blocks]
    sample_videos = len({b["video_id"] for b in sample_blocks})

    print("\n=== SELECTED REPRESENTATIVE SAMPLE ===")
    print(f"Total selected blocks: {len(sample_blocks)} from {sample_videos} distinct videos")
    for lang in ["English", "Hindi", "Bengali"]:
        lang_s = [b for b in sample_blocks if b["language"] == lang]
        s_over = sum(1 for b in lang_s if b["total_tokens"] > SEQ_LEN_SHORT)
        s_under = len(lang_s) - s_over
        print(
            f"  {lang:8s}: {len(lang_s)} blocks (<=128: {s_under}, >128: {s_over}) | "
            f"min={min(b['total_tokens'] for b in lang_s)}, "
            f"max={max(b['total_tokens'] for b in lang_s)}, "
            f"unk_total={sum(b['unk_count'] for b in lang_s)}"
        )

    # 5. Load the cached SentenceTransformer model locally (no download).
    print("\n=== LOADING CACHED EMBEDDING MODEL (OFFLINE) ===")
    load_start = time.perf_counter()
    model = SentenceTransformer(str(snapshot_dir), device="cpu")
    load_ms = (time.perf_counter() - load_start) * 1000.0
    mem_after_load = get_memory_mb()
    print(f"Loaded from local snapshot in {load_ms:.1f} ms")
    print(f"Initial model.max_seq_length: {model.max_seq_length}")
    print(
        f"Process RAM after model load: {mem_after_load['rss_mb']:.2f} MB "
        f"(delta: +{mem_after_load['rss_mb'] - mem_start['rss_mb']:.2f} MB)"
    )

    # 6. Verify exact tokenization behavior through SentenceTransformer itself.
    tok_check_128 = verify_model_tokenization(
        model, sample_texts, SEQ_LEN_SHORT, sep_token_id, expected_counts
    )
    tok_check_256 = verify_model_tokenization(
        model, sample_texts, SEQ_LEN_LONG, sep_token_id, expected_counts
    )

    print("\n=== TRUNCATION VERIFICATION (VIA model.tokenize) ===")
    for check in [tok_check_128, tok_check_256]:
        print(
            f"max_seq_length={check['max_seq_length']} | "
            f"padded_width={check['padded_batch_width']} | "
            f"actual_len=[{check['min_actual_tokens']}, {check['max_actual_tokens']}] | "
            f"truncated_blocks={check['truncated_blocks']}/{len(sample_blocks)} | "
            f"total_dropped_tokens={check['total_dropped_tokens']} | "
            f"missing_sep_at_end={check['missing_sep_at_end']} | "
            f"length_mismatches={check['length_mismatches']}"
        )

    # 7. Warm up once before timing so CPU lazy initialization does not skew results.
    model.max_seq_length = SEQ_LEN_SHORT
    _ = model.encode(sample_texts[:2], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    model.max_seq_length = SEQ_LEN_LONG
    _ = model.encode(sample_texts[:2], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)

    # 8. Measure embeddings A (128) and B (256) with identical texts.
    res_128 = benchmark_encoding(model, sample_texts, SEQ_LEN_SHORT, TIMED_REPEATS)
    res_256 = benchmark_encoding(model, sample_texts, SEQ_LEN_LONG, TIMED_REPEATS)

    # Reverse-order check (1 single run each) to verify no order bias.
    t0 = time.perf_counter()
    model.max_seq_length = SEQ_LEN_LONG
    _ = model.encode(sample_texts, batch_size=BATCH_SIZE, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    rev_256_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    model.max_seq_length = SEQ_LEN_SHORT
    _ = model.encode(sample_texts, batch_size=BATCH_SIZE, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    rev_128_ms = (time.perf_counter() - t0) * 1000.0

    emb_128 = res_128["embeddings"]
    emb_256 = res_256["embeddings"]

    assert emb_128.shape == emb_256.shape == (len(sample_blocks), 384)

    # 9. Compare embedding vectors using cosine similarity.
    per_block = []
    for i, block in enumerate(sample_blocks):
        sim = cosine_similarity(emb_128[i], emb_256[i])
        dropped = block["tokens_over_128"]
        dropped_pct = (dropped / block["total_tokens"] * 100.0) if block["total_tokens"] else 0.0
        per_block.append({
            "index": i + 1,
            "language": block["language"],
            "raw_language": block["raw_language"],
            "video_id": block["video_id"],
            "block_id": block["block_id"],
            "total_tokens": block["total_tokens"],
            "content_tokens": block["content_tokens"],
            "tokens_dropped_at_128": dropped,
            "dropped_pct": dropped_pct,
            "unk_count": block["unk_count"],
            "char_len": block["char_len"],
            "cosine_sim": sim,
            "cosine_dist": 1.0 - sim,
            "truncated_at_128": dropped > 0,
            "truncated_at_256": block["total_tokens"] > SEQ_LEN_LONG,
            "text": block["text"],
            "truncated_tail": block["truncated_tail"],
        })

    all_sims = [r["cosine_sim"] for r in per_block]
    control_sims = [r["cosine_sim"] for r in per_block if not r["truncated_at_128"]]
    trunc_rows = [r for r in per_block if r["truncated_at_128"]]
    trunc_sims = [r["cosine_sim"] for r in trunc_rows]

    print("\n=== RUNTIME & MEMORY COMPARISON ===")
    print(f"Embedding shape: A={emb_128.shape} ({emb_128.dtype}), B={emb_256.shape} ({emb_256.dtype})")
    print(f"Vector storage size (45 blocks): {emb_128.nbytes / 1024:.2f} KB (identical for 128 and 256)")
    print(f"128 tokens | runs(ms)={[round(x, 1) for x in res_128['run_times_ms']]}")
    print(
        f"128 tokens | median={res_128['median_ms']:.1f} ms | "
        f"mean={res_128['mean_ms']:.1f} ms | "
        f"per_block={res_128['median_ms'] / len(sample_blocks):.2f} ms | "
        f"peak_py_alloc={res_128['peak_python_alloc_mb']:.3f} MB | "
        f"rss_after={res_128['rss_after_mb']:.2f} MB | "
        f"peak_rss={res_128['peak_rss_after_mb']:.2f} MB"
    )
    print(f"256 tokens | runs(ms)={[round(x, 1) for x in res_256['run_times_ms']]}")
    print(
        f"256 tokens | median={res_256['median_ms']:.1f} ms | "
        f"mean={res_256['mean_ms']:.1f} ms | "
        f"per_block={res_256['median_ms'] / len(sample_blocks):.2f} ms | "
        f"peak_py_alloc={res_256['peak_python_alloc_mb']:.3f} MB | "
        f"rss_after={res_256['rss_after_mb']:.2f} MB | "
        f"peak_rss={res_256['peak_rss_after_mb']:.2f} MB"
    )
    ratio_med = res_256["median_ms"] / res_128["median_ms"]
    ratio_mean = res_256["mean_ms"] / res_128["mean_ms"]
    print(f"Runtime ratio (256 / 128): median={ratio_med:.2f}x | mean={ratio_mean:.2f}x")
    print(f"Reverse-order check (single run): 256={rev_256_ms:.1f} ms | 128={rev_128_ms:.1f} ms | ratio={rev_256_ms / rev_128_ms:.2f}x")
    proj_128_s = (res_128["median_ms"] / len(sample_blocks)) * total_blocks / 1000.0
    proj_256_s = (res_256["median_ms"] / len(sample_blocks)) * total_blocks / 1000.0
    print(
        f"Linear extrapolation for {total_blocks} blocks (NOT executed): "
        f"128={proj_128_s:.1f}s ({proj_128_s / 60:.2f} min) | "
        f"256={proj_256_s:.1f}s ({proj_256_s / 60:.2f} min)"
    )

    print("\n=== COSINE SIMILARITY SUMMARY (128 vs 256) ===")
    for label, vals in [
        ("All selected blocks", all_sims),
        ("Non-truncated controls (<=128)", control_sims),
        ("Truncated blocks (>128)", trunc_sims),
    ]:
        s = summarize_similarities(vals)
        print(
            f"{label:32s} | n={s['count']:2d} | mean={s['mean']:.6f} | "
            f"med={s['median']:.6f} | min={s['min']:.6f} | max={s['max']:.6f} | "
            f"std={s['std']:.6f}"
        )

    corr_dropped = pearson_corr(
        [r["tokens_dropped_at_128"] for r in trunc_rows],
        [r["cosine_sim"] for r in trunc_rows],
    )
    corr_pct = pearson_corr(
        [r["dropped_pct"] for r in trunc_rows],
        [r["cosine_sim"] for r in trunc_rows],
    )
    print(f"Correlation (tokens_dropped vs cosine_sim, truncated only): r={corr_dropped:.4f}")
    print(f"Correlation (dropped_pct vs cosine_sim, truncated only):    r={corr_pct:.4f}")

    # Cosine similarity breakdown by drop severity buckets.
    print("\n=== COSINE SIMILARITY BY DROPPED TOKEN COUNT ===")
    buckets = [
        ("0 (control)", lambda r: r["tokens_dropped_at_128"] == 0),
        ("1 - 15", lambda r: 1 <= r["tokens_dropped_at_128"] <= 15),
        ("16 - 30", lambda r: 16 <= r["tokens_dropped_at_128"] <= 30),
        ("31 - 50", lambda r: 31 <= r["tokens_dropped_at_128"] <= 50),
        ("> 50", lambda r: r["tokens_dropped_at_128"] > 50),
    ]
    for label, pred in buckets:
        vals = [r["cosine_sim"] for r in per_block if pred(r)]
        if not vals:
            continue
        s = summarize_similarities(vals)
        print(
            f"  {label:12s} | n={s['count']:2d} | mean={s['mean']:.4f} | "
            f"med={s['median']:.4f} | min={s['min']:.4f} | max={s['max']:.4f}"
        )

    print("\n=== LANGUAGE-WISE RESULTS (SELECTED SAMPLE) ===")
    for lang in ["English", "Hindi", "Bengali"]:
        lang_all = [r for r in per_block if r["language"] == lang]
        lang_tr = [r for r in lang_all if r["truncated_at_128"]]
        s_all = summarize_similarities([r["cosine_sim"] for r in lang_all])
        s_tr = summarize_similarities([r["cosine_sim"] for r in lang_tr])
        avg_drop = statistics.mean(r["tokens_dropped_at_128"] for r in lang_tr) if lang_tr else 0.0
        max_drop = max((r["tokens_dropped_at_128"] for r in lang_tr), default=0)
        print(
            f"{lang:8s} | n={len(lang_all):2d} (trunc={len(lang_tr):2d}) | "
            f"all_mean={s_all['mean']:.4f} (min={s_all['min']:.4f}) | "
            f"trunc_mean={s_tr['mean']:.4f} (med={s_tr['median']:.4f}, min={s_tr['min']:.4f}) | "
            f"avg_drop={avg_drop:.1f} | max_drop={max_drop}"
        )

    # Check whether neighbor similarity order inside the sample shifts noticeably.
    # Compare pairwise cosine similarity matrix (off-diagonal) between A and B.
    sim_mat_128 = np.matmul(emb_128, emb_128.T)
    sim_mat_256 = np.matmul(emb_256, emb_256.T)
    tri_idx = np.triu_indices(len(sample_blocks), k=1)
    pair_diffs = np.abs(sim_mat_128[tri_idx] - sim_mat_256[tri_idx])
    print("\n=== PAIRWISE SIMILARITY MATRIX SHIFT (45x45, 990 PAIRS) ===")
    print(
        f"Mean |sim_128 - sim_256|: {pair_diffs.mean():.4f} | "
        f"Median: {np.median(pair_diffs):.4f} | "
        f"P95: {np.percentile(pair_diffs, 95):.4f} | "
        f"Max: {pair_diffs.max():.4f}"
    )

    # 10. Print all 45 selected blocks for full transparency.
    print("\n=== PER-BLOCK RESULTS (ALL 45 BLOCKS) ===")
    print(
        f"{'#':>2} | {'Lang':7s} | {'VideoID':11s} | {'Blk':>3} | "
        f"{'Toks':>4} | {'Drop':>4} | {'Drop%':>5} | {'Unk':>3} | "
        f"{'CosSim':>8} | {'CosDist':>8}"
    )
    for r in per_block:
        print(
            f"{r['index']:>2} | {r['language']:7s} | {r['video_id']:11s} | {r['block_id']:>3} | "
            f"{r['total_tokens']:>4} | {r['tokens_over_128'] if 'tokens_over_128' in r else r['tokens_dropped_at_128']:>4} | "
            f"{r['dropped_pct']:>5.1f} | {r['unk_count']:>3} | "
            f"{r['cosine_sim']:>8.6f} | {r['cosine_dist']:>8.6f}"
        )

    # 11. Highlight top 5 blocks with largest semantic drift (lowest similarity).
    print("\n=== TOP 5 LARGEST EMBEDDING SHIFTS (LOWEST COSINE SIMILARITY) ===")
    worst = sorted(per_block, key=lambda r: r["cosine_sim"])[:5]
    for r in worst:
        print(
            f"\n[{r['language']}] {r['video_id']} block {r['block_id']} | "
            f"tokens={r['total_tokens']} | dropped={r['tokens_dropped_at_128']} ({r['dropped_pct']:.1f}%) | "
            f"cos_sim={r['cosine_sim']:.6f} | cos_dist={r['cosine_dist']:.6f}"
        )
        print(f"  start: {r['text'][:120]!r}")
        print(f"  dropped_tail: {r['truncated_tail'][:180]!r}")

    # Final explicit verification line.
    global_max_tokens = all_counts[-1]
    print("\n=== FINAL 256-TOKEN COVERAGE CHECK ===")
    print(f"Global maximum block length across all {total_blocks} blocks: {global_max_tokens} tokens")
    print(f"Selected sample truncated at 256: {tok_check_256['truncated_blocks']} / {len(sample_blocks)}")
    print(f"Full corpus blocks > 256: {len(over_256)} / {total_blocks}")
    print(
        f"256 tokens handles 100% of blocks without truncation: "
        f"{tok_check_256['truncated_blocks'] == 0 and len(over_256) == 0}"
    )


if __name__ == "__main__":
    main()
