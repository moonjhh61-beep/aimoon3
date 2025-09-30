"""Lightweight client for Grok (xAI) chat completion API."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Dict, Optional

import requests


@dataclass
class GrokClientConfig:
    api_key: str
    model: str = "grok-2-latest"
    base_url: str = "https://api.x.ai"
    timeout: int = 60


class GrokClient:
    """Minimal wrapper matching the ``LLMClient`` interface."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "grok-2-latest",
        base_url: str = "https://api.x.ai",
        timeout: int = 60,
        agency_name: str = "ResearchRunnerAgency",
    ) -> None:
        self._config = GrokClientConfig(api_key=api_key, model=model, base_url=base_url, timeout=timeout)
        self._session = requests.Session()
        self._logger = logging.getLogger(f"{__name__}.{agency_name}")
        self._agency_name = agency_name

    def complete(self, system_prompt: str, user_message: str, *, temperature: float = 0.7) -> str:
        endpoint = f"{self._config.base_url}/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
            "X-API-Key": self._config.api_key,
            "User-Agent": "ResearchRunnerAgency/1.0",
        }
        payload: Dict[str, object] = {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": float(temperature),
        }
        self._logger.info(
            "[Grok] request meta | model=%s temperature=%.2f endpoint=%s",
            self._config.model,
            temperature,
            endpoint,
        )
        response = self._session.post(endpoint, headers=headers, data=json.dumps(payload), timeout=self._config.timeout)
        if response.status_code >= 400:
            snippet = response.text[:500]
            self._logger.error("[Grok] HTTP %s response body: %s", response.status_code, snippet)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("Grok response contained no choices")
        message = choices[0].get("message") or {}
        content: Optional[str] = message.get("content")
        if not content:
            raise RuntimeError("Grok response contained no content")
        text = str(content).strip()
        self._logger.info("[Grok] output\n%s", text)
        return text

    @property
    def model(self) -> str:
        return self._config.model

    def set_model(self, model: str) -> None:
        self._config.model = model


__all__ = ["GrokClient", "GrokClientConfig"]
