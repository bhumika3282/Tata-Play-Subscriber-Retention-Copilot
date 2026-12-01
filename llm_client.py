
"""Reliable client for the offline mock LLM and optional live API."""

import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages, retry rate limits, and return generated text."""
    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if mode == "live":
        import requests

        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise ValueError("LLM_API_KEY environment variable is missing.")

        url = os.getenv("LLM_URL", mock_llm.URL)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        def send_request():
            """Send one request to the configured live endpoint."""
            return requests.post(url, headers=headers, json=payload)

    else:
        headers = {
            "Authorization": "Bearer mock-key",
            "Content-Type": "application/json"
        }

        def send_request():
            """Send one request to the offline mock endpoint."""
            return mock_llm.post(
                mock_llm.URL,
                headers=headers,
                json=payload
            )

    for retry_number in range(4):
        response = send_request()

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "LLM response was cut off because max_tokens was reached."
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number < 3:
                time.sleep(BASE_DELAY * (2 ** retry_number))
                continue

            raise RuntimeError(
                "LLM rate limit error: maximum of 3 retries exceeded."
            )

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed with HTTP {response.status_code}: "
                f"{response.text}"
            )

        raise RuntimeError(
            f"Unexpected LLM error {response.status_code}: {response.text}"
        )
