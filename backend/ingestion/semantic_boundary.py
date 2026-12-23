from functools import lru_cache
from sentence_transformers import SentenceTransformer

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


# generate the embeddings 
def generate_embeddings(blocks):
    """
    Convert candidate text blocks into embedding vectors.

    Each block gets one vector representing its semantic meaning.
    """
    
    if not blocks:
        return []
    
    model = load_embedding_model()
    
    texts = [block["text"] for block in blocks ]
    
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    
    return embeddings
    