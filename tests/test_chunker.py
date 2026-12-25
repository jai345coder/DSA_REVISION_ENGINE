
import json

from backend.ingestion.chunker import build_candidate_blocks

with open(
    "data/processed/processed_transcripts.json",
    encoding="utf-8"
) as file:
    videos = json.load(file)

first_video = videos[0]

blocks = build_candidate_blocks(first_video["segments"])

print("Video:", first_video["title"])
print("Total segments:", len(first_video["segments"]))
print("Candidate blocks:", len(blocks))

for index, block in enumerate(blocks, start=1):
    print(f"\n{'=' * 60}")
    print(f"BLOCK {index}")
    print(f"Time: {block['start_time']} - {block['end_time']}")
    print("START:", block["text"][:150])
    print("END:", block["text"][-150:])
    print("Block ID:", block["block_id"])
    print("Segment IDs:", block["segment_ids"])
