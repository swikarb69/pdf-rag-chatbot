from typing import List


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200
) -> List[str]:
    """Split text recursively using a hierarchy of natural boundaries.

    Hierarchy:
        1. Paragraph breaks ("\n\n")
        2. Sentence boundaries (". ")
        3. Line breaks ("\n")
        4. Word boundaries (" ")
        5. Character-level fallback

    Args:
        text: The string to be chunked.
        chunk_size: Maximum character length for each chunk (must be > 0).
        overlap: Character overlap between consecutive chunks (must be >= 0 and < chunk_size).

    Returns:
        List[str]: List of non-empty text chunks.

    Raises:
        ValueError: If chunk_size or overlap parameters are invalid.
    """
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")
    if not isinstance(overlap, int) or overlap < 0:
        raise ValueError(f"overlap must be a non-negative integer, got {overlap}")
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be strictly less than chunk_size ({chunk_size})")

    if not text:
        return []

    text = text.strip()
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", ".\n", ". ", "\n", " "]

    def _split_text(content: str, seps: List[str]) -> List[str]:
        if not content:
            return []

        if len(content) <= chunk_size:
            return [content]

        # Find the first separator that appears in content
        separator = ""
        new_seps = []
        for i, s in enumerate(seps):
            if s in content:
                separator = s
                new_seps = seps[i + 1:]
                break

        if not separator:
            # Character-level fallback
            chunks = []
            start = 0
            step = chunk_size - overlap
            while start < len(content):
                chunk = content[start:start + chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
                start += step
            return chunks

        # Split on separator
        splits = content.split(separator)
        final_chunks = []
        current_chunk = []
        current_length = 0
        sep_len = len(separator)

        for s in splits:
            item = s.strip()
            if not item:
                continue

            item_len = len(item)

            # If a single item is larger than chunk_size, recursively split it with remaining separators
            if item_len > chunk_size:
                if current_chunk:
                    joined = separator.join(current_chunk).strip()
                    if joined:
                        final_chunks.append(joined)
                    current_chunk = []
                    current_length = 0

                sub_chunks = _split_text(item, new_seps)
                final_chunks.extend(sub_chunks)
                continue

            # Adding this item with separator would exceed chunk_size
            added_length = item_len if not current_chunk else item_len + sep_len
            if current_length + added_length > chunk_size:
                joined = separator.join(current_chunk).strip()
                if joined:
                    final_chunks.append(joined)

                # Maintain overlap by keeping tail elements from current_chunk
                overlap_chunk = []
                overlap_len = 0
                for prev in reversed(current_chunk):
                    prev_added = len(prev) if not overlap_chunk else len(prev) + sep_len
                    if overlap_len + prev_added <= overlap:
                        overlap_chunk.insert(0, prev)
                        overlap_len += prev_added
                    else:
                        break

                current_chunk = overlap_chunk
                current_length = overlap_len

            current_chunk.append(item)
            current_length += item_len if len(current_chunk) == 1 else item_len + sep_len

        if current_chunk:
            joined = separator.join(current_chunk).strip()
            if joined:
                final_chunks.append(joined)

        return final_chunks

    return _split_text(text, separators)