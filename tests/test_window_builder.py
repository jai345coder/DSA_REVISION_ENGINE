
import json

from backend.ingestion.chunker import build_candidate_blocks
from backend.ingestion.window_builder import build_context_windows


# Load your existing processed transcripts.
with open(
    "data/processed/processed_transcripts.json",
    "r",
    encoding="utf-8"
) as file:
    videos = json.load(file)


# Test the first video.
video = videos[0]

# Stage 1: Generate candidate blocks.
blocks = build_candidate_blocks(video["segments"])

# Stage 2: Group blocks into sequential context windows.
windows = build_context_windows(blocks, max_tokens=550)


print("Video:", video["title"])
print("Candidate blocks:", len(blocks))
print("Total windows:", len(windows))


for window in windows:

    print("\n------------------------------")
    print("Window ID:", window["window_id"])
    print("Block IDs:", window["block_ids"])
    print("Estimated tokens:", window["token_count"])

    print("\nBoundaries to evaluate:")

    for boundary in window["boundaries"]:
        print(boundary)
