"""Configuration helpers for ResearchRunnerAgency."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "research_runner_agency_prompt.txt"
DEFAULT_KEY_PATH = PROJECT_ROOT / "secrets" / "llm_api_key.txt"
# Prefer Grok API key but fall back to the previous env var if necessary.
API_KEY_ENV_VAR = "GROK_API_KEY"
LEGACY_ENV_VARS = ("RESEARCH_RUNNER_AGENCY_API_KEY",)


def read_api_key(
    path: Optional[Path] = None,
    *,
    env_var: Optional[str] = None,
) -> str:
    """Return the API key stored in an environment variable or file."""

    env_name = env_var or API_KEY_ENV_VAR
    search_order = (env_name,) + LEGACY_ENV_VARS
    for candidate in search_order:
        env_value = os.getenv(candidate)
        if env_value:
            return env_value.strip()

    key_path = path or DEFAULT_KEY_PATH
    if key_path.exists():
        mapping: dict[str, str] = {}
        fallback_value: Optional[str] = None
        with key_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if "=" in stripped:
                    key, value = stripped.split("=", 1)
                    key = key.strip()
                    value = value.strip()
                    if value:
                        mapping[key] = value
                elif fallback_value is None:
                    fallback_value = stripped

        if env_name in mapping:
            return mapping[env_name]
        for candidate in LEGACY_ENV_VARS:
            if candidate in mapping:
                return mapping[candidate]
        if "GROK_API_KEY" in mapping:
            return mapping["GROK_API_KEY"]
        if fallback_value:
            return fallback_value

    raise ValueError(
        f"No API key found. Set environment variable {env_name} or create {key_path}."
    )


def read_prompt(path: Optional[Path] = None) -> str:
    """Load the base prompt from *path*."""

    prompt_path = path or DEFAULT_PROMPT_PATH
    return prompt_path.read_text(encoding="utf-8").strip()


__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_PROMPT_PATH",
    "DEFAULT_KEY_PATH",
    "API_KEY_ENV_VAR",
    "read_api_key",
    "read_prompt",
]
