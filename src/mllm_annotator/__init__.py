"""mllm-annotator: resumable multimodal-LLM media annotation and embedding.

Gemini is the first (and currently only) backend; the public surface is kept
backend-agnostic so additional providers can be added later.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .config import (
    BACKENDS,
    Backend,
    ConfigError,
    clear_api_key,
    get_api_key,
    has_api_key,
    store_api_key,
)
from .core import MediaItem, RateLimitReached

__all__ = [
    "__version__",
    "BACKENDS",
    "Backend",
    "ConfigError",
    "MediaItem",
    "RateLimitReached",
    "get_api_key",
    "has_api_key",
    "store_api_key",
    "clear_api_key",
]
