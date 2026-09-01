import logging
from typing import List, Tuple, Any
import numpy as np
import faiss

logger = logging.getLogger(__name__)


def retrieve_chunks(
    question_embedding: List[float],
    index: Any,
    chunks: List[str],
    k: int = 3
) -> Tuple[List[str], List[int]]:
    """Retrieve top-k most relevant text chunks and their 0-based indices.

    Normalizes query vector and performs inner product search on the FAISS index.

    Args:
        question_embedding: Embedding vector for the user query.
        index: Populated FAISS index instance.
        chunks: Original list of text chunks aligned with index vectors.
        k: Number of nearest chunks to retrieve.

    Returns:
        Tuple[List[str], List[int]]: (retrieved_chunk_texts, retrieved_0_based_indices).
    """
    if index is None or chunks is None or not question_embedding:
        logger.warning("Invalid retrieval arguments: index, chunks, or question_embedding is None/empty.")
        return [], []

    if index.ntotal == 0 or len(chunks) == 0:
        return [], []

    query = np.array([question_embedding], dtype=np.float32)

    if query.ndim != 2 or query.shape[1] != index.d:
        logger.error(f"Query dimension ({query.shape[1]}) does not match FAISS index dimension ({index.d}).")
        return [], []

    # Normalize query vector for cosine similarity
    faiss.normalize_L2(query)

    effective_k = max(1, min(k, index.ntotal, len(chunks)))
    distances, indices = index.search(query, effective_k)

    retrieved_chunks = []
    retrieved_indices = []

    if indices is not None and len(indices) > 0:
        for idx in indices[0]:
            idx_int = int(idx)
            # FAISS returns -1 for unassigned neighbor slots
            if 0 <= idx_int < len(chunks):
                retrieved_chunks.append(chunks[idx_int])
                retrieved_indices.append(idx_int)

    return retrieved_chunks, retrieved_indices
