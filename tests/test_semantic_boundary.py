
import json

from backend.ingestion.chunker import build_candidate_blocks
from backend.ingestion.semantic_boundary import generate_embeddings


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
