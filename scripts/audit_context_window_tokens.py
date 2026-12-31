"""
Read-only audit script: measure exact MiniLM token counts and truncation risk
for contextual windows built by the project's existing ingestion modules.

Audits BOTH window mechanisms in the codebase:
1. backend/ingestion/semantic_boundary.py
   - calculate_contextual_boundary_similarities(blocks, window_size=2)
   - These left/right contextual windows ARE encoded by
     paraphrase-multilingual-MiniLM-L12-v2 in production.
   - Reused directly with a capture stub replacing load_embedding_model() so
     NO model weights are loaded and NO embeddings are generated.
   - Also reports window_size=1 as a baseline comparison.

2. backend/ingestion/window_builder.py
   - build_context_windows(blocks, max_tokens=550)
   - These overlapping multi-block windows are sized with tiktoken o200k_base
     for LLM boundary detection (Groq openai/gpt-oss-20b), NOT MiniLM.
   - Reused directly and measured with the cached MiniLM tokenizer as well as
     its stored o200k_base token count to quantify tokenizer divergence and
     truncation risk if ever fed to MiniLM.

Strict constraints respected:
- Does NOT modify any production code or JSON files.
- Does NOT generate embeddings or load model weights.
- Does NOT download models (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1).
- Does NOT touch or start Qdrant.
"""

import json
import os
import statistics
import sys
import time
import types
from pathlib import Path
from unittest.mock import patch

# Keep HuggingFace strictly offline so no network requests or downloads happen.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

from tokenizers import Tokenizer

# Allow importing project modules when executed from repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Prevent importing torch/sentence_transformers (slow and unnecessary for a
# tokenization-only audit) while still executing the exact unmodified
# backend/ingestion/semantic_boundary.py window-building code.
if "sentence_transformers" not in sys.modules:
    _st_stub = types.ModuleType("sentence_transformers")

    class _BlockedSentenceTransformer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "Model loading is disabled in this tokenization-only audit script."
            )

    _st_stub.SentenceTransformer = _BlockedSentenceTransformer
    sys.modules["sentence_transformers"] = _st_stub

from backend.ingestion.chunker import build_candidate_blocks
from backend.ingestion.window_builder import build_context_windows
from backend.ingestion.semantic_boundary import (
    MODEL_NAME,
    calculate_contextual_boundary_similarities,
)


MODEL_CACHE_DIR = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / f"models--sentence-transformers--{MODEL_NAME}"
    / "snapshots"
)
TRANSCRIPTS_PATH = PROJECT_ROOT / "data" / "processed" / "processed_transcripts.json"
THRESHOLDS = (128, 256, 512)
LANG_ORDER = ("English", "Hindi", "Bengali")


# ---------------------------------------------------------------------------
# Offline tokenizer and metadata helpers
# ---------------------------------------------------------------------------

def find_cached_snapshot():
    """Locate the local HuggingFace cache snapshot for MiniLM."""
    if not MODEL_CACHE_DIR.exists():
        raise FileNotFoundError(
            f"Cached model folder not found: {MODEL_CACHE_DIR}"
        )

    snapshots = sorted(path for path in MODEL_CACHE_DIR.iterdir() if path.is_dir())
    if not snapshots:
        raise FileNotFoundError(
            f"No snapshot directory found inside: {MODEL_CACHE_DIR}"
        )

    return snapshots[0]


def load_model_metadata(snapshot_dir):
    """Read tokenizer and sequence-length limits from cached config files."""
    st_cfg = json.loads(
        (snapshot_dir / "sentence_bert_config.json").read_text(encoding="utf-8")
    )
    tok_cfg = json.loads(
        (snapshot_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    model_cfg = json.loads(
        (snapshot_dir / "config.json").read_text(encoding="utf-8")
    )
    tok_json = json.loads(
        (snapshot_dir / "tokenizer.json").read_text(encoding="utf-8")
    )

    return {
        "snapshot": snapshot_dir.name,
        "tokenizer_type": tok_json.get("model", {}).get("type"),
        "tokenizer_truncation": tok_json.get("truncation"),
        "tokenizer_padding": tok_json.get("padding"),
        "default_max_seq_length": st_cfg.get("max_seq_length"),
        "tokenizer_model_max_length": tok_cfg.get("model_max_length"),
        "max_position_embeddings": model_cfg.get("max_position_embeddings"),
        "vocab_size": model_cfg.get("vocab_size"),
        "cls_token": tok_cfg.get("cls_token"),
        "sep_token": tok_cfg.get("sep_token"),
        "pad_token": tok_cfg.get("pad_token"),
        "unk_token": tok_cfg.get("unk_token"),
    }


def load_cached_tokenizer(snapshot_dir):
    """Load the actual cached MiniLM fast tokenizer with truncation disabled."""
    tokenizer = Tokenizer.from_file(str(snapshot_dir / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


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
# Capture exact contextual windows from semantic_boundary.py without embedding
# ---------------------------------------------------------------------------

class _CapturedContexts(Exception):
    """Sentinel used to stop execution right after capturing context texts."""

    def __init__(self, texts):
        super().__init__("Captured context strings before model encoding")
        self.texts = texts


class _NoEmbedCaptureModel:
    """Stub replacing SentenceTransformer so encode() never runs."""

    def encode(self, texts, **kwargs):
        raise _CapturedContexts(list(texts))


def capture_semantic_boundary_contexts(blocks, window_size=2):
    """
    Invoke backend.ingestion.semantic_boundary.calculate_contextual_boundary_similarities
    and capture the exact left/right context strings before any model encoding runs.
    """
    if len(blocks) < 2:
        return [], []

    stub_model = _NoEmbedCaptureModel()
    captured = None

    with patch(
        "backend.ingestion.semantic_boundary.load_embedding_model",
        return_value=stub_model,
    ):
        try:
            calculate_contextual_boundary_similarities(blocks, window_size=window_size)
        except _CapturedContexts as exc:
            captured = exc.texts

    if captured is None:
        raise RuntimeError("Failed to capture contexts from semantic_boundary.py")

    half = len(blocks) - 1
    assert len(captured) == 2 * half, (
        f"Expected {2 * half} captured contexts, got {len(captured)}"
    )
    return captured[:half], captured[half:]


# ---------------------------------------------------------------------------
# Statistics and formatting helpers
# ---------------------------------------------------------------------------

def percentile(sorted_values, pct):
    """Compute nearest-rank percentile from a sorted sequence of numbers."""
    if not sorted_values:
        return 0
    idx = int(round((pct / 100.0) * (len(sorted_values) - 1)))
    return sorted_values[idx]


def summarize_counts(values, thresholds=THRESHOLDS):
    """Compute min, max, median, mean, percentiles, and threshold exceedances."""
    if not values:
        return {
            "count": 0,
            "min": 0,
            "max": 0,
            "median": 0.0,
            "mean": 0.0,
            "p90": 0,
            "p95": 0,
            "p99": 0,
            "exceed": {t: {"count": 0, "pct": 0.0, "avg_drop": 0.0, "max_drop": 0, "total_drop": 0} for t in thresholds},
        }

    ordered = sorted(values)
    total = len(ordered)
    exceed = {}
    for t in thresholds:
        over = [v - t for v in ordered if v > t]
        cnt = len(over)
        exceed[t] = {
            "count": cnt,
            "pct": (cnt / total) * 100.0,
            "avg_drop": statistics.mean(over) if over else 0.0,
            "max_drop": max(over) if over else 0,
            "total_drop": sum(over),
        }

    return {
        "count": total,
        "min": ordered[0],
        "max": ordered[-1],
        "median": statistics.median(ordered),
        "mean": statistics.mean(ordered),
        "p90": percentile(ordered, 90),
        "p95": percentile(ordered, 95),
        "p99": percentile(ordered, 99),
        "exceed": exceed,
    }


def build_histogram(values, buckets):
    """Return (label, count, pct) rows for token count buckets."""
    total = len(values)
    rows = []
    for label, pred in buckets:
        cnt = sum(1 for v in values if pred(v))
        pct = (cnt / total * 100.0) if total else 0.0
        rows.append((label, cnt, pct))
    return rows


def decode_dropped_tail(tokenizer, enc_content_ids, total_tokens, special_tokens, limit):
    """Decode the exact text suffix dropped when truncating to `limit` tokens."""
    if total_tokens <= limit:
        return ""
    kept_content = max(0, limit - special_tokens)
    dropped_ids = enc_content_ids[kept_content:]
    return tokenizer.decode(dropped_ids).strip()


def print_summary_block(title, stats, show_content_note=True):
    """Print a consistent statistics summary block."""
    print(f"\n--- {title} ---")
    if stats["count"] == 0:
        print("  No windows.")
        return
    print(f"  Count:  {stats['count']:,}")
    print(
        f"  Min:    {stats['min']} | Median: {stats['median']:.1f} | "
        f"Mean: {stats['mean']:.2f} | Max: {stats['max']}"
    )
    print(
        f"  P90:    {stats['p90']} | P95: {stats['p95']} | P99: {stats['p99']}"
    )
    for t in THRESHOLDS:
        ex = stats["exceed"][t]
        extra = ""
        if ex["count"] > 0:
            extra = (
                f" | avg_drop={ex['avg_drop']:.2f} | "
                f"max_drop={ex['max_drop']} | total_drop={ex['total_drop']:,}"
            )
        print(
            f"  > {t:3d} tokens: {ex['count']:6,} / {stats['count']:,} "
            f"({ex['pct']:6.2f}%){extra}"
        )


def print_language_table(title, records, token_key="total_tokens"):
    """Print language-wise token and truncation statistics."""
    print(f"\n--- {title} ---")
    header = (
        f"{'Language':<10} {'Vids':>4} {'Windows':>8} {'Min':>5} {'Med':>7} "
        f"{'Mean':>7} {'Max':>5} {'>128':>14} {'>256':>14} {'>512':>14}"
    )
    print(header)
    print("-" * len(header))
    for lang in LANG_ORDER:
        subset = [r for r in records if r["language"] == lang]
        if not subset:
            continue
        vals = [r[token_key] for r in subset]
        st = summarize_counts(vals)
        vids = len({r["video_id"] for r in subset})
        print(
            f"{lang:<10} {vids:>4} {st['count']:>8,} {st['min']:>5} "
            f"{st['median']:>7.1f} {st['mean']:>7.2f} {st['max']:>5} "
            f"{st['exceed'][128]['count']:>6,} ({st['exceed'][128]['pct']:5.1f}%) "
            f"{st['exceed'][256]['count']:>6,} ({st['exceed'][256]['pct']:5.1f}%) "
            f"{st['exceed'][512]['count']:>6,} ({st['exceed'][512]['pct']:5.1f}%)"
        )


# ---------------------------------------------------------------------------
# Audit runners
# ---------------------------------------------------------------------------

def tokenize_unique_texts(tokenizer, texts, cls_id, sep_id, cache=None):
    """
    Tokenize texts once each using encode_batch (add_special_tokens=True) and
    verify that every sequence is wrapped with <s> and </s> so content token
    counts are exact without a second tokenization pass.
    """
    if cache is None:
        cache = {}

    missing = []
    seen_missing = set()
    for text in texts:
        if text not in cache and text not in seen_missing:
            seen_missing.add(text)
            missing.append(text)

    if missing:
        chunk_size = 512
        for start in range(0, len(missing), chunk_size):
            batch = missing[start:start + chunk_size]
            encoded_batch = tokenizer.encode_batch(batch, add_special_tokens=True)
            for text, enc in zip(batch, encoded_batch):
                ids = enc.ids
                assert len(ids) >= 2 and ids[0] == cls_id and ids[-1] == sep_id, (
                    f"Unexpected special-token wrapping: first={ids[:1]}, last={ids[-1:]}"
                )
                cache[text] = ids

    return cache


def audit_semantic_boundary_windows(
    videos,
    tokenizer,
    cls_id,
    sep_id,
    tok_cache,
    window_size=2,
    capture_examples=True,
):
    """
    Collect and tokenize all left/right contextual windows produced by
    semantic_boundary.calculate_contextual_boundary_similarities().
    """
    raw_entries = []
    all_texts = []
    total_videos_with_boundaries = 0
    edge_count = 0
    full_count = 0

    for video in videos:
        video_id = video["video_id"]
        lang = map_language_group(video.get("language", ""))
        raw_lang = video.get("language", "")
        blocks = build_candidate_blocks(video["segments"])

        if len(blocks) < 2:
            continue

        total_videos_with_boundaries += 1
        left_contexts, right_contexts = capture_semantic_boundary_contexts(
            blocks, window_size=window_size
        )

        for side, texts in (("left", left_contexts), ("right", right_contexts)):
            for i, text in enumerate(texts):
                if side == "left":
                    start_idx = max(0, i - window_size + 1)
                    end_idx = i + 1
                else:
                    start_idx = i + 1
                    end_idx = min(len(blocks), i + 1 + window_size)

                block_ids = tuple(b["block_id"] for b in blocks[start_idx:end_idx])
                num_blocks = len(block_ids)
                if num_blocks == 1:
                    edge_count += 1
                else:
                    full_count += 1

                # Verify our block-ID mapping matches the captured string verbatim.
                expected_text = " ".join(b["text"] for b in blocks[start_idx:end_idx])
                assert text == expected_text, (
                    f"Context mismatch in {video_id} boundary {i} ({side})"
                )

                all_texts.append(text)
                raw_entries.append({
                    "video_id": video_id,
                    "video_title": video["title"],
                    "raw_language": raw_lang,
                    "language": lang,
                    "boundary_index": i,
                    "boundary_label": f"B{blocks[i]['block_id']}_B{blocks[i + 1]['block_id']}",
                    "side": side,
                    "block_ids": block_ids,
                    "num_blocks": num_blocks,
                    "char_len": len(text),
                    "text": text,
                })

    # Tokenize all unique window texts in batched Rust calls.
    tokenize_unique_texts(tokenizer, all_texts, cls_id, sep_id, cache=tok_cache)

    records = []
    unique_records = []
    seen_unique_keys = set()
    for entry in raw_entries:
        ids = tok_cache[entry["text"]]
        total_tokens = len(ids)
        content_tokens = total_tokens - 2
        rec = {
            "video_id": entry["video_id"],
            "video_title": entry["video_title"],
            "raw_language": entry["raw_language"],
            "language": entry["language"],
            "boundary_index": entry["boundary_index"],
            "boundary_label": entry["boundary_label"],
            "side": entry["side"],
            "block_ids": entry["block_ids"],
            "num_blocks": entry["num_blocks"],
            "char_len": entry["char_len"],
            "total_tokens": total_tokens,
            "content_tokens": content_tokens,
            "special_tokens": 2,
        }
        if capture_examples:
            rec["text"] = entry["text"]
            rec["content_ids"] = ids[1:-1]

        records.append(rec)

        unique_key = (entry["video_id"], entry["block_ids"])
        if unique_key not in seen_unique_keys:
            seen_unique_keys.add(unique_key)
            unique_records.append(rec)

    return {
        "window_size": window_size,
        "videos_with_boundaries": total_videos_with_boundaries,
        "edge_windows": edge_count,
        "full_windows": full_count,
        "records": records,
        "unique_records": unique_records,
    }


def audit_window_builder_windows(videos, tokenizer, cls_id, sep_id, tok_cache, max_tokens=550):
    """
    Collect and tokenize all overlapping context windows produced by
    backend.ingestion.window_builder.build_context_windows().
    """
    raw_entries = []
    texts_to_tokenize = []
    over_550_o200k = 0

    for video in videos:
        video_id = video["video_id"]
        lang = map_language_group(video.get("language", ""))
        raw_lang = video.get("language", "")
        blocks = build_candidate_blocks(video["segments"])

        if not blocks:
            continue

        windows = build_context_windows(blocks, max_tokens=max_tokens)
        for win in windows:
            joined_text = " ".join(b["text"] for b in win["blocks"])
            block_texts = [b["text"] for b in win["blocks"]]
            texts_to_tokenize.append(joined_text)
            texts_to_tokenize.extend(block_texts)

            o200k_tokens = win["token_count"]
            if o200k_tokens > max_tokens:
                over_550_o200k += 1

            raw_entries.append({
                "video_id": video_id,
                "video_title": video["title"],
                "raw_language": raw_lang,
                "language": lang,
                "window_id": win["window_id"],
                "block_ids": tuple(win["block_ids"]),
                "num_blocks": len(win["blocks"]),
                "num_boundaries": len(win["boundaries"]),
                "char_len": len(joined_text),
                "o200k_tokens": o200k_tokens,
                "text": joined_text,
                "block_texts": block_texts,
            })

    tokenize_unique_texts(tokenizer, texts_to_tokenize, cls_id, sep_id, cache=tok_cache)

    records = []
    block_sum_diff = []
    for entry in raw_entries:
        ids = tok_cache[entry["text"]]
        total_tokens = len(ids)
        content_tokens = total_tokens - 2
        sum_block_content = sum(len(tok_cache[bt]) - 2 for bt in entry["block_texts"])
        block_sum_diff.append(content_tokens - sum_block_content)
        o200k_tokens = entry["o200k_tokens"]

        records.append({
            "video_id": entry["video_id"],
            "video_title": entry["video_title"],
            "raw_language": entry["raw_language"],
            "language": entry["language"],
            "window_id": entry["window_id"],
            "block_ids": entry["block_ids"],
            "num_blocks": entry["num_blocks"],
            "num_boundaries": entry["num_boundaries"],
            "char_len": entry["char_len"],
            "o200k_tokens": o200k_tokens,
            "total_tokens": total_tokens,
            "content_tokens": content_tokens,
            "special_tokens": 2,
            "minilm_to_o200k_ratio": (total_tokens / o200k_tokens) if o200k_tokens else 0.0,
            "text": entry["text"],
            "content_ids": ids[1:-1],
        })

    return {
        "max_tokens_o200k": max_tokens,
        "over_550_o200k": over_550_o200k,
        "min_join_diff": min(block_sum_diff) if block_sum_diff else 0,
        "max_join_diff": max(block_sum_diff) if block_sum_diff else 0,
        "records": records,
    }


def print_examples_over_limit(title, records, tokenizer, limit=256):
    """Print representative windows that exceed `limit` tokens."""
    exceeding = sorted(
        (r for r in records if r["total_tokens"] > limit),
        key=lambda r: r["total_tokens"],
    )
    print(f"\n--- {title} (limit={limit}) ---")
    if not exceeding:
        print(f"  None exceed {limit} tokens.")
        return

    picks = [
        ("Mild overflow (just over limit)", exceeding[0]),
        ("Median overflow", exceeding[len(exceeding) // 2]),
        ("95th pct overflow", exceeding[int(len(exceeding) * 0.95)]),
        ("Worst-case (maximum tokens)", exceeding[-1]),
    ]
    for label, rec in picks:
        dropped = rec["total_tokens"] - limit
        dropped_pct = (dropped / rec["total_tokens"]) * 100.0
        tail = decode_dropped_tail(
            tokenizer,
            rec["content_ids"],
            rec["total_tokens"],
            rec["special_tokens"],
            limit,
        )
        print(f"\n  [{label}]")
        id_str = (
            f"boundary={rec['boundary_label']} ({rec['side']})"
            if "boundary_label" in rec
            else f"window_id={rec['window_id']} (o200k={rec['o200k_tokens']})"
        )
        print(
            f"    video={rec['video_id']} ({rec['language']}) | {id_str} | "
            f"blocks={list(rec['block_ids'])} | chars={rec['char_len']}"
        )
        print(
            f"    minilm_tokens={rec['total_tokens']} "
            f"(content={rec['content_tokens']} + special={rec['special_tokens']}) | "
            f"dropped_at_{limit}={dropped} ({dropped_pct:.1f}%)"
        )
        print(f"    text_start={rec['text'][:110]!r}")
        print(f"    dropped_tail_start={tail[:160]!r}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t_start = time.perf_counter()
    snapshot_dir = find_cached_snapshot()
    meta = load_model_metadata(snapshot_dir)
    tokenizer = load_cached_tokenizer(snapshot_dir)
    cls_id = tokenizer.token_to_id(meta["cls_token"])
    sep_id = tokenizer.token_to_id(meta["sep_token"])
    tok_cache = {}

    with open(TRANSCRIPTS_PATH, "r", encoding="utf-8") as file:
        videos = json.load(file)

    total_blocks = sum(len(build_candidate_blocks(v["segments"])) for v in videos)

    print("=== CACHED MINILM TOKENIZER CONFIG (OFFLINE, NO MODEL LOADED) ===")
    print(f"Model: {MODEL_NAME}")
    print(f"Local snapshot: {meta['snapshot']}")
    print(f"Tokenizer type: {meta['tokenizer_type']} | vocab_size: {meta['vocab_size']}")
    print(
        f"Special tokens: cls={meta['cls_token']} (id={cls_id}) | "
        f"sep={meta['sep_token']} (id={sep_id}) | "
        f"pad={meta['pad_token']} | unk={meta['unk_token']}"
    )
    print(f"tokenizer.json truncation: {meta['tokenizer_truncation']}")
    print(f"tokenizer.json padding: {meta['tokenizer_padding']}")
    print(f"sentence_bert_config.json max_seq_length: {meta['default_max_seq_length']}")
    print(f"tokenizer_config.json model_max_length: {meta['tokenizer_model_max_length']}")
    print(f"config.json max_position_embeddings: {meta['max_position_embeddings']}")

    print("\n=== CORPUS OVERVIEW ===")
    print(f"Videos loaded: {len(videos)}")
    print(f"Total candidate blocks (build_candidate_blocks): {total_blocks:,}")
    print(f"Expected total adjacent boundaries: {total_blocks - len(videos):,}")

    # ------------------------------------------------------------------
    # Audit A: semantic_boundary.py contextual windows (window_size=2)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("AUDIT A: semantic_boundary.py CONTEXTUAL WINDOWS (window_size=2)")
    print("=" * 78)
    sem2 = audit_semantic_boundary_windows(
        videos, tokenizer, cls_id, sep_id, tok_cache, window_size=2, capture_examples=True
    )
    recs2 = sem2["records"]
    uniq2 = sem2["unique_records"]
    stats_all2 = summarize_counts([r["total_tokens"] for r in recs2])
    stats_content2 = summarize_counts([r["content_tokens"] for r in recs2])
    stats_left2 = summarize_counts([r["total_tokens"] for r in recs2 if r["side"] == "left"])
    stats_right2 = summarize_counts([r["total_tokens"] for r in recs2 if r["side"] == "right"])
    stats_edge2 = summarize_counts([r["total_tokens"] for r in recs2 if r["num_blocks"] == 1])
    stats_full2 = summarize_counts([r["total_tokens"] for r in recs2 if r["num_blocks"] == 2])
    stats_uniq2 = summarize_counts([r["total_tokens"] for r in uniq2])

    print(f"Videos with >=2 blocks: {sem2['videos_with_boundaries']}")
    print(
        f"Total context strings encoded (left + right): {len(recs2):,} "
        f"(full 2-block: {sem2['full_windows']:,}, edge 1-block: {sem2['edge_windows']:,})"
    )
    print(f"Unique (video_id, block_ids) windows: {len(uniq2):,}")
    print(f"Observed special tokens per window: {sorted({r['special_tokens'] for r in recs2})}")

    print_summary_block("All encoded contextual windows (with special tokens)", stats_all2)
    print_summary_block("All encoded contextual windows (content tokens only)", stats_content2)
    print_summary_block("Unique contextual windows (deduplicated per video)", stats_uniq2)
    print_summary_block("Left contexts only", stats_left2)
    print_summary_block("Right contexts only", stats_right2)
    print_summary_block("Full 2-block windows only", stats_full2)
    print_summary_block("Edge 1-block windows only", stats_edge2)

    affected_vids_256 = len({r["video_id"] for r in recs2 if r["total_tokens"] > 256})
    affected_vids_128 = len({r["video_id"] for r in recs2 if r["total_tokens"] > 128})
    affected_vids_512 = len({r["video_id"] for r in recs2 if r["total_tokens"] > 512})
    print(
        f"\nVideos with >=1 context window >128: {affected_vids_128}/{sem2['videos_with_boundaries']} | "
        f">256: {affected_vids_256}/{sem2['videos_with_boundaries']} | "
        f">512: {affected_vids_512}/{sem2['videos_with_boundaries']}"
    )

    print_language_table("semantic_boundary (window_size=2) BY LANGUAGE", recs2)

    # Full 2-block breakdown by language
    full_recs2 = [r for r in recs2 if r["num_blocks"] == 2]
    print_language_table("semantic_boundary (window_size=2, FULL 2-BLOCK ONLY) BY LANGUAGE", full_recs2)

    hist_buckets_sem = [
        ("<= 128", lambda n: n <= 128),
        ("129 - 192", lambda n: 129 <= n <= 192),
        ("193 - 256", lambda n: 193 <= n <= 256),
        ("257 - 300", lambda n: 257 <= n <= 300),
        ("301 - 350", lambda n: 301 <= n <= 350),
        ("351 - 400", lambda n: 351 <= n <= 400),
        ("401 - 512", lambda n: 401 <= n <= 512),
        ("> 512", lambda n: n > 512),
    ]
    print("\n--- Histogram: semantic_boundary (window_size=2, all encoded windows) ---")
    for label, cnt, pct in build_histogram([r["total_tokens"] for r in recs2], hist_buckets_sem):
        print(f"  {label:>10}: {cnt:>6,} ({pct:6.2f}%)")

    # Truncation percentage loss at 256
    over_256_sem = [r for r in recs2 if r["total_tokens"] > 256]
    if over_256_sem:
        pct_losses = [(r["total_tokens"] - 256) / r["total_tokens"] * 100.0 for r in over_256_sem]
        print(
            f"\nLoss severity among windows >256 tokens (n={len(over_256_sem):,}): "
            f"avg_loss={statistics.mean(pct_losses):.2f}% | "
            f"median_loss={statistics.median(pct_losses):.2f}% | "
            f"max_loss={max(pct_losses):.2f}%"
        )

    print_examples_over_limit("Representative semantic_boundary windows losing text at 256", recs2, tokenizer, limit=256)

    # Quick baseline check: window_size=1 (exact same production function)
    print("\n--- Baseline Comparison: semantic_boundary.py (window_size=1) ---")
    sem1 = audit_semantic_boundary_windows(
        videos, tokenizer, cls_id, sep_id, tok_cache, window_size=1, capture_examples=False
    )
    stats_all1 = summarize_counts([r["total_tokens"] for r in sem1["records"]])
    print_summary_block("All encoded contextual windows (window_size=1)", stats_all1)

    # ------------------------------------------------------------------
    # Audit B: window_builder.py LLM context windows (max_tokens=550)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("AUDIT B: window_builder.py LLM CONTEXT WINDOWS (max_tokens=550, o200k_base)")
    print("=" * 78)
    wb = audit_window_builder_windows(
        videos, tokenizer, cls_id, sep_id, tok_cache, max_tokens=550
    )
    recs_wb = wb["records"]
    stats_wb_minilm = summarize_counts([r["total_tokens"] for r in recs_wb])
    stats_wb_content = summarize_counts([r["content_tokens"] for r in recs_wb])
    stats_wb_o200k = summarize_counts([r["o200k_tokens"] for r in recs_wb], thresholds=(128, 256, 512, 550))

    print(f"Total windows built (build_context_windows, max_tokens=550): {len(recs_wb):,}")
    print(f"Windows >550 o200k_base tokens (forced 2-block minimum): {wb['over_550_o200k']}")
    print(f"Avg blocks per window: {statistics.mean(r['num_blocks'] for r in recs_wb):.2f}")
    print(
        f"Block count distribution: "
        + ", ".join(
            f"{k} blocks={sum(1 for r in recs_wb if r['num_blocks'] == k)}"
            for k in sorted({r["num_blocks"] for r in recs_wb})
        )
    )
    print(
        f"Joined vs sum-of-blocks content token delta: "
        f"min={wb['min_join_diff']}, max={wb['max_join_diff']}"
    )

    print_summary_block("window_builder windows — MiniLM tokens (with special tokens)", stats_wb_minilm)
    print_summary_block("window_builder windows — MiniLM content tokens only", stats_wb_content)

    print("\n--- window_builder windows — stored o200k_base token_count ---")
    print(
        f"  Count:  {stats_wb_o200k['count']:,} | "
        f"Min: {stats_wb_o200k['min']} | Median: {stats_wb_o200k['median']:.1f} | "
        f"Mean: {stats_wb_o200k['mean']:.2f} | Max: {stats_wb_o200k['max']} | "
        f"P95: {stats_wb_o200k['p95']}"
    )
    for t in (128, 256, 512, 550):
        ex = stats_wb_o200k["exceed"][t]
        print(f"  > {t:3d} o200k tokens: {ex['count']:5,} / {stats_wb_o200k['count']:,} ({ex['pct']:6.2f}%)")

    wb_vids_256 = len({r["video_id"] for r in recs_wb if r["total_tokens"] > 256})
    wb_vids_512 = len({r["video_id"] for r in recs_wb if r["total_tokens"] > 512})
    print(
        f"\nVideos with >=1 window_builder window >256 MiniLM tokens: {wb_vids_256}/{len(videos)} | "
        f">512 MiniLM tokens: {wb_vids_512}/{len(videos)}"
    )

    print_language_table("window_builder (MiniLM tokens) BY LANGUAGE", recs_wb)

    print("\n--- Tokenizer Divergence: MiniLM / o200k_base Ratio by Language ---")
    for lang in LANG_ORDER:
        subset = [r for r in recs_wb if r["language"] == lang]
        if not subset:
            continue
        ratios = [r["minilm_to_o200k_ratio"] for r in subset]
        print(
            f"  {lang:<10} | mean={statistics.mean(ratios):.3f}x | "
            f"median={statistics.median(ratios):.3f}x | "
            f"min={min(ratios):.3f}x | max={max(ratios):.3f}x"
        )

    hist_buckets_wb = [
        ("<= 128", lambda n: n <= 128),
        ("129 - 256", lambda n: 129 <= n <= 256),
        ("257 - 512", lambda n: 257 <= n <= 512),
        ("513 - 650", lambda n: 513 <= n <= 650),
        ("651 - 750", lambda n: 651 <= n <= 750),
        ("751 - 850", lambda n: 751 <= n <= 850),
        ("> 850", lambda n: n > 850),
    ]
    print("\n--- Histogram: window_builder (MiniLM tokens, with special tokens) ---")
    for label, cnt, pct in build_histogram([r["total_tokens"] for r in recs_wb], hist_buckets_wb):
        print(f"  {label:>10}: {cnt:>6,} ({pct:6.2f}%)")

    # Loss severity at 256 and 512 for window_builder windows
    for lim in (256, 512):
        over = [r for r in recs_wb if r["total_tokens"] > lim]
        if over:
            pct_losses = [(r["total_tokens"] - lim) / r["total_tokens"] * 100.0 for r in over]
            print(
                f"Loss severity at {lim} MiniLM tokens (n={len(over):,}): "
                f"avg_loss={statistics.mean(pct_losses):.2f}% | "
                f"median_loss={statistics.median(pct_losses):.2f}% | "
                f"max_loss={max(pct_losses):.2f}%"
            )

    print_examples_over_limit("Representative window_builder windows >256 MiniLM tokens", recs_wb, tokenizer, limit=256)

    # Explicit yes/no answer for the core audit question
    print("\n" + "=" * 78)
    print("CONCLUSION: DO CONTEXT WINDOWS LOSE TEXT AT 256 TOKENS?")
    print("=" * 78)
    print(
        f"1. semantic_boundary.py (window_size=2, ACTUALLY encoded by MiniLM): "
        f"{'YES' if stats_all2['exceed'][256]['count'] > 0 else 'NO'} — "
        f"{stats_all2['exceed'][256]['count']:,} / {stats_all2['count']:,} windows "
        f"({stats_all2['exceed'][256]['pct']:.2f}%) exceed 256 tokens "
        f"(and {stats_all2['exceed'][512]['count']:,} exceed 512)."
    )
    print(
        f"2. window_builder.py (max_tokens=550 o200k_base, LLM-only, NOT MiniLM): "
        f"{'YES (if ever sent to MiniLM)' if stats_wb_minilm['exceed'][256]['count'] > 0 else 'NO'} — "
        f"{stats_wb_minilm['exceed'][256]['count']:,} / {stats_wb_minilm['count']:,} windows "
        f"({stats_wb_minilm['exceed'][256]['pct']:.2f}%) exceed 256 MiniLM tokens "
        f"(and {stats_wb_minilm['exceed'][512]['count']:,} / {stats_wb_minilm['count']:,}, "
        f"{stats_wb_minilm['exceed'][512]['pct']:.2f}%, exceed 512)."
    )
    print(f"\nElapsed time: {time.perf_counter() - t_start:.2f}s (unique texts tokenized: {len(tok_cache):,})")


if __name__ == "__main__":
    main()
