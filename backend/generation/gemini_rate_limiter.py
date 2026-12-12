
"""
Shared Gemini API rate limiter and retry handler.
"""

import time
import threading

from google.genai import errors

MIN_REQUEST_INTERVAL = 5
MAX_RETRIES = 2

_lock = threading.Lock()
_last_request = 0.0


def safe_generate(client, **kwargs):

    global _last_request

    for attempt in range(MAX_RETRIES + 1):

        with _lock:

            elapsed = time.monotonic() - _last_request

            if elapsed < MIN_REQUEST_INTERVAL:
                time.sleep(
                    MIN_REQUEST_INTERVAL - elapsed
                )

            _last_request = time.monotonic()

            try:

                return client.models.generate_content(
                    **kwargs
                )

            except errors.APIError as e:

                if e.code != 429:
                    raise

                if attempt == MAX_RETRIES:
                    raise

                wait_time = 65 * (attempt + 1)

                print(
                    f"[Gemini] Rate limit reached. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)
