import os
import time
import logging
from google import genai
from google.genai import errors

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

logger = logging.getLogger(__name__)

MAX_RETRIES = 4
BASE_DELAY  = 2   # seconds — doubles each retry: 2, 4, 8, 16


def ask_gemini(question, context):
    prompt = f"""
You are an intelligent PDF assistant.

Answer ONLY using the provided context.

If the answer is not found in the context, say:
"I could not find that information in the uploaded documents."

Context:
{context}

Question:
{question}
"""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            return response.text

        except errors.ServerError as e:
            # 503 / 529 — server overloaded, retry with backoff
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY ** attempt
                logger.warning(f"Gemini 503 on attempt {attempt}/{MAX_RETRIES}. Retrying in {delay}s…")
                time.sleep(delay)
            else:
                raise RuntimeError(
                    "Gemini is currently overloaded. Please wait a moment and try again."
                ) from e

        except errors.ClientError as e:
            # 4xx errors — bad request, invalid key, quota exceeded etc. Don't retry.
            raise RuntimeError(f"Gemini API error: {e}") from e