
import json
from pathlib import Path

from backend.ingestion.chunker import build_candidate_blocks
from backend.ingestion.window_builder import build_context_windows
from backend.ingestion.boundary_detector import detect_all_windows


# --------------------------------------------------
# STAGE 1: LOAD TRANSCRIPT
# --------------------------------------------------

with open(
    "data/processed/processed_transcripts.json",
    "r",
    encoding="utf-8"
) as file:
    videos = json.load(file)

video = videos[0]


# --------------------------------------------------
# STAGE 2: GENERATE BLOCKS AND WINDOWS
# --------------------------------------------------

blocks = build_candidate_blocks(video["segments"])

windows = build_context_windows(
    blocks,
    max_tokens=550
)

print("Video:", video["title"])
print("Candidate blocks:", len(blocks))
print("Total windows:", len(windows))


# --------------------------------------------------
# STAGE 3: REAL LLM BOUNDARY DETECTION
# --------------------------------------------------

print("\nStarting real Groq boundary detection...")

decisions = detect_all_windows(
    video["title"],
    windows
)


# --------------------------------------------------
# STAGE 4: VERIFY RESULTS
# --------------------------------------------------

expected_boundary_ids = {
    boundary["boundary_id"]
    for window in windows
    for boundary in window["boundaries"]
}

returned_boundary_ids = [
    decision["boundary_id"]
    for decision in decisions
]

# Every expected boundary must have exactly one decision.
assert len(returned_boundary_ids) == len(set(returned_boundary_ids)), (
    "Duplicate boundary decisions detected!"
)

assert set(returned_boundary_ids) == expected_boundary_ids, (
    "Missing or unexpected boundary decisions!"
)

print("\nLLM evaluation completed.")
print("Total decisions:", len(decisions))


# --------------------------------------------------
# STAGE 5: SAVE RESULTS
# --------------------------------------------------

output_data = {
    "video_title": video["title"],
    "total_blocks": len(blocks),
    "total_windows": len(windows),
    "total_boundaries": len(expected_boundary_ids),
    "total_decisions": len(decisions),
    "decisions": decisions
}

output_path = Path("data/processed/boundary_decisions.json")

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    output_path,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        output_data,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\nResults saved successfully!")
print("Output:", output_path)
print("\nREAL BOUNDARY DETECTION COMPLETED!")
