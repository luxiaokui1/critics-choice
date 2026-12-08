"""Small OpenAI-compatible JSON client with auditable usage accounting."""
import json
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .telemetry import ExecutionLedger


class JsonChatClient:
    def __init__(
        self, base_url: str, api_key: str, model: str,
        provider: str = "openai-compatible", timeout: int = 60,
        extra_headers: Optional[Dict[str, str]] = None,
        max_retries: int = 6,
        temperature: float = 0.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.provider = provider
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})
        self.max_retries = int(max_retries)
        # 0 = always pick the most likely token (repeatable answers); higher
        # values sample from the distribution (used for self-consistency voting).
        self.temperature = float(temperature)

    # HTTP statuses that mean "try again later" (rate limit / overloaded server).
    RETRYABLE_STATUS = (429, 500, 502, 503, 504)

    def _post_with_retry(self, url: str, data: bytes, headers: Dict[str, str]) -> Dict[str, Any]:
        """POST the request, retrying transient failures with exponential backoff.

        Hosted models (e.g. Gemini free tier) often answer 429/503 under load.
        The original client failed the whole review on the first such error;
        here we wait 2, 4, 8, ... seconds (capped at 60) and try again.
        A fresh Request is built for every attempt: urllib adds Host and
        Content-Length headers to a Request object when it is sent, and
        re-sending the same object makes Google's front end answer HTTP 400.
        """
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code not in self.RETRYABLE_STATUS or attempt == self.max_retries:
                    raise
                last_error = exc
            except (urllib.error.URLError, socket.timeout) as exc:
                if attempt == self.max_retries:
                    raise
                last_error = exc
            time.sleep(min(60.0, 2.0 ** (attempt + 1)))
        raise RuntimeError("retry loop exited unexpectedly: %s" % last_error)

    def complete_json(
        self, role: str, system: str, user: str,
        ledger: Optional[ExecutionLedger] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        if max_tokens:
            payload["max_tokens"] = int(max_tokens)
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self.extra_headers)
        url = self.base_url + "/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        started = time.monotonic()
        try:
            body = self._post_with_retry(url, data, headers)
            content = body["choices"][0]["message"]["content"]
            result = json.loads(content)
            if isinstance(result, list):
                # Some models (e.g. Gemini) answer a "list the findings" prompt
                # with a bare JSON array; accept it as {"findings": [...]}.
                result = {"findings": result}
            if not isinstance(result, dict):
                raise ValueError("model JSON root is not an object")
            if ledger:
                ledger.record_model(
                    role, self.provider, self.model, body.get("usage") or {},
                    int((time.monotonic() - started) * 1000), True,
                )
            return result
        except urllib.error.HTTPError as exc:
            detail = exc.read(1000).decode("utf-8", errors="replace")
            message = "%s API returned HTTP %d: %s" % (
                self.provider, exc.code, detail,
            )
        except (urllib.error.URLError, socket.timeout, ValueError, KeyError,
                IndexError, TypeError, json.JSONDecodeError) as exc:
            message = "%s JSON request failed: %s" % (self.provider, exc)
        if ledger:
            ledger.record_model(
                role, self.provider, self.model, {},
                int((time.monotonic() - started) * 1000), False, message,
            )
        raise RuntimeError(message)
