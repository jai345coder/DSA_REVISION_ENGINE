"""
Analysis-only script: measure candidate block token lengths for the project's
current embedding model (paraphrase-multilingual-MiniLM-L12-v2).

This script:
- Reads the cached model config and tokenizer.json directly from the local
  HuggingFace cache (no downloads, no model weights loaded, no embeddings built).
- Loads all videos from data/processed/processed_transcripts.json.
- Calls the existing backend.ingestion.chunker.build_candidate_blocks().
- Reports exact token statistics and representative overflowing examples.

It does NOT modify any production code, config, or JSON file.
"""

import json
import statistics
import sys
from pathlib import Path

from tokenizers import Tokenizer

# Allow running directly from the project root (python scripts/analyze_embedding_tokens.py).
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


def find_cached_snapshot():
    """Return the local snapshot folder for the cached embedding model."""
    if not MODEL_CACHE_DIR.exists():
        raise FileNotFoundError(
            f"Cached model not found at {MODEL_CACHE_DIR}."
        )

    snapshots = sorted(
        path for path in MODEL_CACHE_DIR.iterdir() if path.is_dir()
    )
    if not snapshots:
        raise FileNotFoundError(
            f"No snapshot directory found inside {MODEL_CACHE_DIR}."
        )

    return snapshots[0]


def load_model_metadata(snapshot_dir):
    """Read key tokenizer and sequence-length limits from the cached configs."""
    st_config = json.loads(
        (snapshot_dir / "sentence_bert_config.json").read_text(encoding="utf-8")
    )
    tok_config = json.loads(
        (snapshot_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    model_config = json.loads(
        (snapshot_dir / "config.json").read_text(encoding="utf-8")
    )

    return {
        "effective_max_seq_length": st_config["max_seq_length"],
        "tokenizer_model_max_length": tok_config.get("model_max_length"),
        "max_position_embeddings": model_config.get("max_position_embeddings"),
        "vocab_size": model_config.get("vocab_size"),
        "cls_token": tok_config.get("cls_token"),
        "sep_token": tok_config.get("sep_token"),
    }


def percentile(sorted_values, pct):
    """Compute a simple nearest-rank percentile from a sorted list of ints."""
    if not sorted_values:
        return 0
    index = int(round((pct / 100) * (len(sorted_values) - 1)))
    return sorted_values[index]


def build_histogram(token_counts, limit):
    """Group token counts into readable buckets for distribution reporting."""
    buckets = [
        ("1 - 64", lambda n: n <= 64),
        ("65 - 96", lambda n: 65 <= n <= 96),
        ("97 - 112", lambda n: 97 <= n <= 112),
        (f"113 - {limit}", lambda n: 113 <= n <= limit),
        (f"{limit + 1} - 144", lambda n: limit + 1 <= n <= 144),
        ("145 - 160", lambda n: 145 <= n <= 160),
        ("161 - 192", lambda n: 161 <= n <= 192),
        ("193 - 256", lambda n: 193 <= n <= 256),
        ("257 - 512", lambda n: 257 <= n <= 512),
        ("> 512", lambda n: n > 512),
    ]

    total = len(token_counts)
    rows = []
    for label, predicate in buckets:
        count = sum(1 for n in token_counts if predicate(n))
        pct = (count / total * 100) if total else 0.0
        rows.append((label, count, pct))
    return rows


def main():
    """Run token-length analysis on all candidate blocks across all videos."""
    snapshot_dir = find_cached_snapshot()
    meta = load_model_metadata(snapshot_dir)
    limit = meta["effective_max_seq_length"]

    # Load the model's actual fast tokenizer directly (no torch/model load).
    tokenizer_path = snapshot_dir / "tokenizer.json"
    raw_tokenizer_json = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    tokenizer_truncation = raw_tokenizer_json.get("truncation")
    tokenizer_model_type = raw_tokenizer_json["model"]["type"]

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    # Disable truncation so we measure the TRUE full length of every block
    # instead of clamping values at 128.
    tokenizer.no_truncation()
    tokenizer.no_padding()

    with open(TRANSCRIPTS_PATH, "r", encoding="utf-8") as file:
        videos = json.load(file)

    records = []
    for video in videos:
        video_id = video["video_id"]
        blocks = build_candidate_blocks(video["segments"])
        for block in blocks:
            text = block["text"]

            # add_special_tokens=True reflects the actual sequence fed to the
            # model (<s> + content tokens + </s>).
            enc_with_special = tokenizer.encode(text, add_special_tokens=True)
            enc_no_special = tokenizer.encode(text, add_special_tokens=False)

            total_tokens = len(enc_with_special.ids)
            content_tokens = len(enc_no_special.ids)

            # Calculate how much text is kept vs silently dropped at `limit`.
            truncated_tail = ""
            if total_tokens > limit:
                kept_content_count = limit - (total_tokens - content_tokens)
                dropped_ids = enc_no_special.ids[kept_content_count:]
                truncated_tail = tokenizer.decode(dropped_ids).strip()

            records.append({
                "video_id": video_id,
                "video_title": video["title"],
                "block_id": block["block_id"],
                "char_len": len(text),
                "total_tokens": total_tokens,
                "content_tokens": content_tokens,
                "special_tokens": total_tokens - content_tokens,
                "tokens_over_limit": max(0, total_tokens - limit),
                "text": text,
                "truncated_tail": truncated_tail,
            })

    total_counts = sorted(r["total_tokens"] for r in records)
    content_counts = sorted(r["content_tokens"] for r in records)
    exceeding = [r for r in records if r["total_tokens"] > limit]
    over_256 = [r for r in records if r["total_tokens"] > 256]
    over_512 = [r for r in records if r["total_tokens"] > 512]
    total_blocks = len(records)

    print("=== EMBEDDING MODEL TOKENIZER CONFIG ===")
    print(f"Model: {MODEL_NAME}")
    print(f"Snapshot: {snapshot_dir.name}")
    print(f"Tokenizer type: {tokenizer_model_type} (vocab_size={meta['vocab_size']})")
    print(f"Special tokens: {meta['cls_token']} (start) and {meta['sep_token']} (end)")
    print(f"Effective SentenceTransformers max_seq_length: {limit}")
    print(f"tokenizer.json truncation setting: {tokenizer_truncation}")
    print(f"tokenizer_config.json model_max_length: {meta['tokenizer_model_max_length']}")
    print(f"config.json max_position_embeddings: {meta['max_position_embeddings']}")
    print(f"Observed special tokens added per block: {sorted(set(r['special_tokens'] for r in records))}")
    print(f"Max content tokens allowed inside limit {limit}: {limit - 2}")

    print("\n=== DATASET & TOKEN SUMMARY (WITH SPECIAL TOKENS) ===")
    print(f"Videos analyzed: {len(videos)}")
    print(f"Total candidate blocks: {total_blocks}")
    print(f"Min tokens: {total_counts[0]}")
    print(f"Max tokens: {total_counts[-1]}")
    print(f"Average (mean) tokens: {statistics.mean(total_counts):.2f}")
    print(f"Median tokens: {statistics.median(total_counts):.1f}")
    print(f"P90 tokens: {percentile(total_counts, 90)}")
    print(f"P95 tokens: {percentile(total_counts, 95)}")
    print(f"P99 tokens: {percentile(total_counts, 99)}")

    print("\n=== CONTENT TOKENS ONLY (WITHOUT SPECIAL TOKENS) ===")
    print(f"Min: {content_counts[0]}, Max: {content_counts[-1]}, "
          f"Mean: {statistics.mean(content_counts):.2f}, "
          f"Median: {statistics.median(content_counts):.1f}")

    print("\n=== LIMIT EXCEEDANCE ===")
    pct_exceeding = len(exceeding) / total_blocks * 100
    print(f"Blocks > {limit} tokens (truncated by current limit): "
          f"{len(exceeding)} / {total_blocks} ({pct_exceeding:.2f}%)")
    if exceeding:
        avg_dropped = statistics.mean(r["tokens_over_limit"] for r in exceeding)
        max_dropped = max(r["tokens_over_limit"] for r in exceeding)
        print(f"Average tokens dropped per truncated block: {avg_dropped:.2f}")
        print(f"Maximum tokens dropped in a single block: {max_dropped}")
    print(f"Blocks > 256 tokens: {len(over_256)} ({len(over_256)/total_blocks*100:.2f}%)")
    print(f"Blocks > 512 tokens: {len(over_512)} ({len(over_512)/total_blocks*100:.2f}%)")

    # Compare against videos affected.
    affected_videos = len({r["video_id"] for r in exceeding})
    print(f"Videos with at least 1 truncated block: {affected_videos} / {len(videos)}")

    print("\n=== TOKEN COUNT DISTRIBUTION (WITH SPECIAL TOKENS) ===")
    for label, count, pct in build_histogram(total_counts, limit):
        print(f"  {label:>10}: {count:>5} blocks ({pct:5.2f}%)")

    # Pick representative exceeding examples: mild (~130), medium (~median excess),
    # and the top worst-case blocks.
    print("\n=== REPRESENTATIVE EXCEEDING BLOCKS ===")
    if exceeding:
        exceeding_sorted = sorted(exceeding, key=lambda r: r["total_tokens"])
        picks = [
            ("Mild overflow (just over 128)", exceeding_sorted[0]),
            ("Typical overflow (median exceeding)", exceeding_sorted[len(exceeding_sorted) // 2]),
            ("High overflow (95th pct exceeding)", exceeding_sorted[int(len(exceeding_sorted) * 0.95)]),
            ("Second-largest block", exceeding_sorted[-2]),
            ("Worst-case (maximum tokens)", exceeding_sorted[-1]),
        ]
        for label, item in picks:
            print(f"\n[{label}]")
            print(f"  video_id: {item['video_id']} | block_id: {item['block_id']} | "
                  f"chars: {item['char_len']}")
            print(f"  total_tokens: {item['total_tokens']} "
                  f"(content={item['content_tokens']} + special={item['special_tokens']}) | "
                  f"dropped: {item['tokens_over_limit']} tokens")
            print(f"  text_start: {item['text'][:120]!r}")
            print(f"  truncated_tail: {item['truncated_tail'][:180]!r}")


if __name__ == "__main__":
    main()
