"""
Shared LLM provider configuration for OpenAI-compatible chat completion APIs.

Supported providers (select via --provider):
  - deepseek  : DeepSeek API
  - qwen      : Qwen (DashScope compatible mode) — default model Qwen3.6-Plus
  - gemini    : Google Gemini — default model Gemini 3.1 Pro Preview
  - openai    : OpenAI — default model GPT-5.5

API keys are read from environment variables only (never hard-coded).
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from urllib.request import Request, urlopen


PROVIDER_CHOICES = ("deepseek", "qwen", "gemini", "openai")


@dataclass(frozen=True)
class LLMProviderSpec:
    name: str
    default_model: str
    api_url: str
    api_key_env: str
    api_url_env: str


PROVIDERS: Dict[str, LLMProviderSpec] = {
    "deepseek": LLMProviderSpec(
        name="deepseek",
        default_model="deepseek-v4-flash",
        api_url="https://api.deepseek.com/v1/chat/completions",
        api_key_env="DEEPSEEK_API_KEY",
        api_url_env="DEEPSEEK_API_URL",
    ),
    "qwen": LLMProviderSpec(
        name="qwen",
        default_model="qwen3.6-plus",
        api_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        api_key_env="QWEN_API_KEY",
        api_url_env="QWEN_API_URL",
    ),
    "gemini": LLMProviderSpec(
        name="gemini",
        default_model="gemini-3.1-pro-preview",
        api_url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        api_key_env="GEMINI_API_KEY",
        api_url_env="GEMINI_API_URL",
    ),
    "openai": LLMProviderSpec(
        name="openai",
        default_model="gpt-5.5",
        api_url="https://api.openai.com/v1/chat/completions",
        api_key_env="OPENAI_API_KEY",
        api_url_env="OPENAI_API_URL",
    ),
}

# User-facing model labels -> API model id
MODEL_ALIASES: Dict[str, str] = {
    "deepseek-v4-flash": "deepseek-v4-flash",
    "qwen3.6-plus": "qwen3.6-plus",
    "qwen3.6-plus-preview": "qwen3.6-plus",
    "gemini-3.1-pro-preview": "gemini-3.1-pro-preview",
    "gemini 3.1 pro preview": "gemini-3.1-pro-preview",
    "gpt-5.5": "gpt-5.5",
    "gpt-5.5-preview": "gpt-5.5",
}


def normalize_model_id(model: str) -> str:
    key = str(model or "").strip()
    if not key:
        return key
    alias = MODEL_ALIASES.get(key.lower())
    return alias if alias else key


def resolve_provider(name: str) -> LLMProviderSpec:
    key = str(name or "deepseek").strip().lower()
    if key not in PROVIDERS:
        allowed = ", ".join(PROVIDER_CHOICES)
        raise ValueError(f"Unknown provider {name!r}. Allowed: {allowed}")
    return PROVIDERS[key]


@dataclass(frozen=True)
class ResolvedLLMConfig:
    provider: str
    model: str
    api_url: str
    api_key: Optional[str]


def resolve_llm_config(
    *,
    provider: str,
    model: Optional[str] = None,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ResolvedLLMConfig:
    spec = resolve_provider(provider)
    resolved_model = normalize_model_id(model) if model else spec.default_model
    resolved_url = (api_url or os.environ.get(spec.api_url_env) or spec.api_url).strip()
    resolved_key = (api_key or os.environ.get(spec.api_key_env) or os.environ.get("LLM_API_KEY") or "").strip()
    return ResolvedLLMConfig(
        provider=spec.name,
        model=resolved_model,
        api_url=resolved_url,
        api_key=resolved_key or None,
    )


def add_llm_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_provider: str = "deepseek",
) -> None:
    parser.add_argument(
        "--provider",
        default=default_provider,
        choices=list(PROVIDER_CHOICES),
        help="LLM provider: deepseek, qwen (Qwen3.6-Plus), gemini (Gemini 3.1 Pro Preview), openai (GPT-5.5).",
    )
    parser.add_argument(
        "--api_key",
        default=None,
        help="Optional API key override. Otherwise read from provider-specific env var (see config/env.example).",
    )
    parser.add_argument(
        "--api_url",
        default=None,
        help="Optional chat completions URL override. Otherwise use provider default or *_API_URL env var.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model id override. Defaults: deepseek-v4-flash, qwen3.6-plus, gemini-3.1-pro-preview, gpt-5.5.",
    )


def warn_if_missing_api_key(cfg: ResolvedLLMConfig, *, context: str = "LLM") -> None:
    import logging

    if cfg.api_key:
        return
    spec = PROVIDERS[cfg.provider]
    logging.warning(
        "%s: no --api_key and %s (or LLM_API_KEY) is not set; requests may fail",
        context,
        spec.api_key_env,
    )


def http_post_json(
    url: str,
    payload: Dict[str, Any],
    api_key: Optional[str],
    *,
    timeout_s: int = 120,
    user_agent: str = "terra-llm/1.0",
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": user_agent}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, data=body, headers=headers, method="POST")
    with urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def call_chat_completion(
    *,
    api_url: str,
    api_key: Optional[str],
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout_s: int = 120,
    user_agent: str = "terra-llm/1.0",
) -> Tuple[str, Dict[str, Any]]:
    payload = {
        "model": normalize_model_id(model),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    raw_json = http_post_json(
        api_url,
        payload,
        api_key=api_key,
        timeout_s=int(timeout_s),
        user_agent=user_agent,
    )
    content = ""
    try:
        choices = raw_json.get("choices") or []
        if choices and isinstance(choices, list):
            msg = (choices[0] or {}).get("message") or {}
            content = msg.get("content") or ""
    except Exception:
        content = ""
    return content, raw_json


