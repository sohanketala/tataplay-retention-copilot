import os
import time
import requests
import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"


def call_llm(
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 300,
    url: str | None = None,
    api_key: str | None = None,
) -> str:
    """Send a chat-completion request to the offline mock or a live OpenRouter-compatible endpoint.

    Retries up to 3 times on HTTP 429 with exponential backoff (0.05 * 2**n seconds),
    raises immediately on 400/401/404, and logs a warning if finish_reason is 'length'.
    """
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    if mode == "live":
        target_url = url or os.getenv("LLM_BASE_URL", mock_llm.URL)
        token = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        post_fn = requests.post
    else:
        target_url = url or mock_llm.URL
        token = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "offline-mock-key")
        post_fn = mock_llm.post

    headers = {
        "Authorization": f"Bearer {token}" if token else "",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        resp = post_fn(target_url, headers=headers, json=payload, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                print("[WARN] Response truncated: finish_reason='length'")
            return choice["message"]["content"]
        if resp.status_code == 429:
            if attempt < MAX_RETRIES:
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError("Rate limit (429) persisted after 3 retries.")
        if resp.status_code in (400, 401, 404):
            err_msg = resp.json().get("error", {}).get("message", "HTTP Error")
            raise RuntimeError(f"LLM API error {resp.status_code}: {err_msg}")
        raise RuntimeError(f"Unexpected HTTP status {resp.status_code}")

    raise RuntimeError("Exhausted retries unexpectedly.")


def run_client_demos() -> None:
    """Execute the four Part D Task 1 client verification demonstrations."""
    print("=== PART D: TASK 1 — LLM CLIENT DEMOS ===")

    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hi"}], api_key="")
    except RuntimeError as exc:
        print(f"(a1) Missing auth caught: {exc}")

    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hi"}], url="https://openrouter.ai/api/v1/wrong")
    except RuntimeError as exc:
        print(f"(a2) Wrong URL caught: {exc}")

    mock_llm.reset()
    short_out = call_llm([{"role": "user", "content": "Hello"}], max_tokens=3)
    print(f"(b) max_tokens=3 output: '{short_out}'")

    mock_llm.reset()
    no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
    with_mem = call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Nice to meet you, Asha."},
            {"role": "user", "content": "What is my name?"},
        ]
    )
    print(f"(c) Without history: '{no_mem}' | With history: '{with_mem}'")

    mock_llm.reset()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    total_posts = mock_llm._state["calls"]
    print(f"(d) 30 completed calls -> total post() calls={total_posts}, recovered 429s={total_posts - 30}")


if __name__ == "__main__":
    run_client_demos()