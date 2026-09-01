import os
import time
import logging
from typing import List, Union, Callable, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()

logger = logging.getLogger(__name__)

_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

_MODEL = "gemini-embedding-001"
MAX_RETRIES = 4
BASE_DELAY = 2.0  # Delays: 2s, 4s, 8s, 16s


def get_embedding(text: str) -> List[float]:
    """Generate embedding vector for a single text using Gemini API.

    Retries transient API errors (429, 503, 529) with exponential backoff.

    Args:
        text: Input text string.

    Returns:
        List[float]: Embedding vector values.

    Raises:
        RuntimeError: If embedding generation fails after max retries or on fatal API error.
    """
    if not text:
        raise ValueError("Input text for embedding cannot be empty.")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = _client.models.embed_content(
                model=_MODEL,
                contents=text
            )
            if not result.embeddings or not result.embeddings[0].values:
                raise RuntimeError("Embedding response returned no vector values.")
            return list(result.embeddings[0].values)

        except errors.ServerError as e:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    f"Gemini ServerError ({getattr(e, 'code', 'unknown')}) on attempt {attempt}/{MAX_RETRIES}. Retrying in {delay}s…"
                )
                time.sleep(delay)
            else:
                raise RuntimeError(
                    f"Gemini embedding failed after {MAX_RETRIES} attempts due to server overload: {e}"
                ) from e

        except errors.APIError as e:
            # Check for rate limit / quota 429 or 503/529
            is_transient = getattr(e, "code", None) in (429, 503, 529) or "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if is_transient and attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    f"Gemini API rate limit/transient error on attempt {attempt}/{MAX_RETRIES}. Retrying in {delay}s…"
                )
                time.sleep(delay)
            else:
                raise RuntimeError(f"Gemini embedding API error: {e}") from e

        except Exception as e:
            if attempt < MAX_RETRIES and ("429" in str(e) or "503" in str(e) or "529" in str(e)):
                delay = BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    f"Transient embedding exception on attempt {attempt}/{MAX_RETRIES}: {e}. Retrying in {delay}s…"
                )
                time.sleep(delay)
            else:
                raise RuntimeError(f"Unexpected error during embedding generation: {e}") from e

    raise RuntimeError("Failed to generate embedding vector.")


def get_embeddings_batch(
    texts: Union[str, List[str]],
    max_workers: int = 5,
    progress_callback: Optional[Callable[[int, int], None]] = None
) -> List[List[float]]:
    """Generate embeddings for multiple texts concurrently preserving original ordering.

    Args:
        texts: A string or list of strings to embed.
        max_workers: Max number of concurrent worker threads.
        progress_callback: Optional callback invoked with (completed_count, total_count).

    Returns:
        List[List[float]]: List of embedding vectors aligned with input order.

    Raises:
        RuntimeError: If any embedding task fails after retries.
    """
    if isinstance(texts, str):
        texts = [texts]

    total = len(texts)
    if total == 0:
        if progress_callback:
            progress_callback(0, 0)
        return []

    if total == 1:
        embedding = get_embedding(texts[0])
        if progress_callback:
            progress_callback(1, 1)
        return [embedding]

    results: List[Optional[List[float]]] = [None] * total
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(get_embedding, text): i
            for i, text in enumerate(texts)
        }

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                emb = future.result()
                results[idx] = emb
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)
            except Exception as e:
                logger.error(f"Embedding failed for item index {idx}: {e}")
                raise RuntimeError(f"Batch embedding failed at index {idx}: {e}") from e

    return [vec for vec in results if vec is not None]
