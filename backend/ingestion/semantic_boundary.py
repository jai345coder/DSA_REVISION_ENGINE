from functools import lru_cache
from sentence_transformers import SentenceTransformer
import numpy as np
# - @paraphrase: Designed to understand semantic similarity between text.
# - @MiniLM: A relatively lightweight language model.
# - L12: Uses 12 transformer layers.
# - v2: Model version.``
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

@lru_cache(maxsize=1)#python remembers model and reuses it

def load_embedding_model():
    """Load the model once and reuse it"""
    print("Loading Sentence Transform model....")
    model = SentenceTransformer(MODEL_NAME)
    print("Embedding model loaded.")
    return model



def calculate_adjacent_similarities(embeddings):
    """
    Calculate cosine similarity between every pair
    of neighbouring candidate blocks.

    Example:
    B1 compared with B2
    B2 compared with B3
    B3 compared with B4
    """

    # No comparison is possible with fewer than 2 embeddings.
    if len(embeddings) < 2:
        return []

    similarities = []

    # Compare each embedding with the next embedding.
    for i in range(len(embeddings) - 1):

        vector_a = embeddings[i]
        vector_b = embeddings[i + 1]

        # Calculate dot product of the two vectors.
        dot_product = np.dot(vector_a, vector_b)

        # Calculate the magnitude (length) of each vector.
        magnitude_a = np.linalg.norm(vector_a)
        magnitude_b = np.linalg.norm(vector_b)

        # Avoid division by zero.
        denominator = magnitude_a * magnitude_b

        if denominator == 0:
            similarity = 0.0
        else:
            # Apply the cosine similarity formula.
            similarity = dot_product / denominator

        similarities.append(float(similarity))

    return similarities


def generate_embeddings(blocks):
    """
    Convert candidate text blocks into embedding vectors.

    Each block gets one numerical vector representing
    its semantic meaning.
    """

    # No text means there is nothing to embed.
    if not blocks:
        return []

    # Get the previously loaded model.
    model = load_embedding_model()

    # Extract only text; timestamps are not needed by the model.
    texts = [block["text"] for block in blocks]

    # Generate one normalized embedding vector per text block.
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings



def calculate_contextual_boundary_similarities(blocks, window_size=2):
    """
    Compare the context before and after each possible boundary.

    Example:
    Left context:  B1 + B2
    Right context: B3 + B4

    This gives us more context than comparing only B2 and B3.
    """
    if len(blocks) < 2:
        return []

    model = load_embedding_model()

    left_contexts = []
    right_contexts = []

    # Build separate context windows around every possible boundary.
    for i in range(len(blocks) - 1):

        # Select the current block and preceding blocks.
        left_start = max(0, i - window_size + 1)
        left_text = " ".join(
            block["text"] for block in blocks[left_start:i + 1]
        )

        # Select the next block and following blocks.
        right_end = min(len(blocks), i + 1 + window_size)
        right_text = " ".join(
            block["text"] for block in blocks[i + 1:right_end]
        )

        left_contexts.append(left_text)
        right_contexts.append(right_text)

    # Encode all context windows together for efficiency.
    all_contexts = left_contexts + right_contexts

    embeddings = model.encode(
        all_contexts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    total = len(left_contexts)
    similarities = []

    # Compare the left and right context embeddings.
    for i in range(total):
        left_vector = embeddings[i]
        right_vector = embeddings[total + i]

        similarity = np.dot(left_vector, right_vector)
        similarities.append(float(similarity))

    return similarities
