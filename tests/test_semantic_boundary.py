
import json

from backend.ingestion.chunker import build_candidate_blocks
from backend.ingestion.semantic_boundary import (generate_embeddings , calculate_adjacent_similarities , calculate_contextual_boundary_similarities)


# Load processed transcripts
with open(
    "data/processed/processed_transcripts.json",
    "r",
    encoding="utf-8"
) as file:
    videos = json.load(file)


# Take the first video for testing
first_video = videos[0]

# Generate candidate blocks
blocks = build_candidate_blocks(first_video["segments"])

print("Video:", first_video["title"])
print("Candidate blocks:", len(blocks))


# Generate embeddings
embeddings = generate_embeddings(blocks)

print("\nEmbedding results:")
print("Total embeddings:", len(embeddings))
print("Vector dimensions:", embeddings.shape[1])

# Inspect the first embedding
print("\nFirst embedding (first 5 values):")
print(embeddings[0][:5])

# Verify
assert len(embeddings) == len(blocks)
assert embeddings.shape[1] == 384

print("\nEmbedding generation successful!")


# Compare every neighbouring pair of embeddings.
similarities = calculate_adjacent_similarities(embeddings)

print("\nAdjacent block similarities:")

# Display the similarity score for each neighbouring pair.
for i, score in enumerate(similarities):
    print(f"Block {i + 1} vs Block {i + 2}: {score:.4f}")

print("\nTotal comparisons:", len(similarities))


# Compare the context on both sides of every possible boundary.
contextual_scores = calculate_contextual_boundary_similarities(
    blocks,
    window_size=2
)

print("\nContextual boundary similarities:")

for i, score in enumerate(contextual_scores):
    print(f"Block {i + 1} vs Block {i + 2}: {score:.4f}")

print("\nTotal contextual comparisons:", len(contextual_scores))

# Verify that each possible boundary has one comparison.
assert len(contextual_scores) == len(blocks) - 1

# # Use 0.35 only as an inspection threshold.
# # This is NOT our final semantic boundary threshold.
# inspection_threshold = 0.35

# print("\n--- Suspicious neighbouring blocks ---")

# for i, score in enumerate(similarities):

#     # Inspect pairs whose similarity is below our temporary threshold.
#     if score < inspection_threshold:

#         # Get the original candidate blocks.
#         block_a = blocks[i]
#         block_b = blocks[i + 1]

#         print("\n" + "=" * 60)
#         print(f"Similarity: {score:.4f}")

#         # Display the first block with its timestamps.
#         print(
#             f"\nBLOCK {i + 1} "
#             f"({block_a['start_time']} - {block_a['end_time']} sec)"
#         )
#         print(block_a["text"])

#         # Display the immediately following block.
#         print(
#             f"\nBLOCK {i + 2} "
#             f"({block_b['start_time']} - {block_b['end_time']} sec)"
#         )
#         print(block_b["text"])

# print("\nInspection completed!")
