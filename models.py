"""Model configuration for Groq (openai/gpt-oss-120b) with Streamlit Secrets + .env support."""

from __future__ import annotations

import os
from typing import Any, TypeVar

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel

GROQ_MODEL = "openai/gpt-oss-120b"

TModel = TypeVar("TModel", bound=BaseModel)


def _load_env_once() -> None:
    """Load local .env if present (used outside Streamlit Cloud)."""
    load_dotenv(override=False)


def get_groq_api_key() -> str:
    """Resolve GROQ_API_KEY from Streamlit secrets first, then environment/.env."""
    _load_env_once()

    try:
        import streamlit as st

        secret_val = st.secrets.get("GROQ_API_KEY", "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        # Outside Streamlit runtime or no secrets.toml file present.
        pass

    return os.getenv("GROQ_API_KEY", "").strip()


def has_groq_key() -> bool:
    """Return True when a non-empty GROQ_API_KEY is available."""
    return bool(get_groq_api_key())


def get_groq_model(temperature: float = 0.2, max_tokens: int = 800) -> ChatGroq:
    """Return a ChatGroq client pinned to openai/gpt-oss-120b.

    openai/gpt-oss-120b counts reasoning tokens toward max_tokens, so we use
    reasoning_effort='low' and pad max_tokens to avoid empty or truncated JSON.
    """
    api_key = get_groq_api_key()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Add it to .streamlit/secrets.toml "
            "(for local/Streamlit Cloud) or .env."
        )
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens + 900,
        reasoning_effort="low",
        max_retries=6,
    )


def with_strict_schema(model: ChatGroq, schema: type[TModel]) -> Any:
    """Bind a Pydantic schema using Groq's strict json_schema constrained decoding."""
    return model.with_structured_output(schema, method="json_schema", strict=True)
