import logging
from typing import List, Union
import faiss
import numpy as np

logger = logging.getLogger(__name__)


def create_faiss_index(embeddings: Union[List[List[float]], np.ndarray]) -> faiss.Index:
    """Create an optimal FAISS vector index for normalized embeddings.

    Uses IndexFlatIP for small vector counts (<100) for exact inner-product (cosine) search,
    and IndexHNSWFlat for larger vector counts (>=100) for fast approximate search.

    Args:
        embeddings: List of embedding vectors or 2D numpy array.

    Returns:
        faiss.Index: Configured and populated FAISS index.

    Raises:
        ValueError: If input embeddings are empty, non-2D, or contain invalid dimensions.
    """
    if embeddings is None or len(embeddings) == 0:
        raise ValueError("Cannot create FAISS index from empty embeddings.")

    embeddings_np = np.array(embeddings, dtype=np.float32)

    if embeddings_np.ndim != 2:
        raise ValueError(f"Embeddings must be a 2D array, got shape {embeddings_np.shape}.")

    n_vecs, dimension = embeddings_np.shape

    if dimension == 0:
        raise ValueError("Embedding dimension cannot be zero.")

    # L2 normalize vectors for cosine similarity search via inner product
    faiss.normalize_L2(embeddings_np)

    if n_vecs < 100:
        logger.info(f"Creating exact IndexFlatIP for {n_vecs} vectors ({dimension}D).")
        index = faiss.IndexFlatIP(dimension)
    else:
        logger.info(f"Creating approximate IndexHNSWFlat for {n_vecs} vectors ({dimension}D).")
        index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80
        index.hnsw.efSearch = 32

    index.add(embeddings_np)
    return index
