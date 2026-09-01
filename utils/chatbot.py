import os
import time
import logging
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

logger = logging.getLogger(__name__)

_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

_MODEL = "gemini-2.5-flash"
MAX_RETRIES = 4
BASE_DELAY = 2.0  # Delays: 2s, 4s, 8s, 16s

SYSTEM_INSTRUCTION = (
    "You are an intelligent PDF assistant.\n\n"
    "Answer ONLY using the provided context.\n\n"
    "If the answer cannot be found in the provided context, say:\n"
    '"I could not find that information in the uploaded documents."'
)


def ask_gemini(question: str, context: str) -> str:
    """Generate an answer using Gemini 2.5 Flash based strictly on the provided context.

    Includes retry logic with exponential backoff for API rate limits (429) and
    server overload (503/529).

    Args:
        question: User query string.
        context: Context text retrieved from vector search.

    Returns:
        str: Model response text.

    Raises:
        RuntimeError: If Gemini API fails after retries or returns fatal error.
    """
    if not question:
        raise ValueError("Question cannot be empty.")

    prompt = f"Context:\n{context}\n\nQuestion:\n{question}"

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.2,
    )

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = _client.models.generate_content(
                model=_MODEL,
                contents=prompt,
                config=config,
            )
            if not response or not response.text:
                raise RuntimeError("Empty response received from Gemini model.")
            return response.text.strip()

        except errors.ServerError as e:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    f"Gemini ServerError ({getattr(e, 'code', 'unknown')}) on attempt {attempt}/{MAX_RETRIES}. Retrying in {delay}s…"
                )
                time.sleep(delay)
            else:
                raise RuntimeError(
                    "Gemini is currently overloaded. Please wait a moment and try again."
                ) from e

        except errors.APIError as e:
            is_transient = getattr(e, "code", None) in (429, 503, 529) or "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if is_transient and attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    f"Gemini API rate limit/transient error on attempt {attempt}/{MAX_RETRIES}. Retrying in {delay}s…"
                )
                time.sleep(delay)
            else:
                raise RuntimeError(f"Gemini API error: {e}") from e

        except Exception as e:
            if attempt < MAX_RETRIES and ("429" in str(e) or "503" in str(e) or "529" in str(e)):
                delay = BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    f"Transient Gemini exception on attempt {attempt}/{MAX_RETRIES}: {e}. Retrying in {delay}s…"
                )
                time.sleep(delay)
            else:
                raise RuntimeError(f"Gemini generation error: {e}") from e

    raise RuntimeError("Failed to get response from Gemini.")