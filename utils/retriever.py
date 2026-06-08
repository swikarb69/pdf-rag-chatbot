import numpy as np

def retrieve_chunks(question_embeddings, index, chunks, k=3):
    query = np.array([question_embeddings], dtype=np.float32)
    distances, indices = index.search(query, k)

    results = []

    for idx in indices[0]:
        results.append(chunks[idx])

    return results