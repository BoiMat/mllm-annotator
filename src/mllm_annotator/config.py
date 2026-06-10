"""API key resolution and secure storage for mllm-annotator.

Keys are resolved, in order, from:

1. an environment variable (``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``);
2. a ``.env`` file in the current working directory;
3. the OS keyring (Windows Credential Manager / macOS Keychain / Secret
   Service), where the GUI stores keys the user enters.

The keyring is optional at runtime: if the ``keyring`` package or its backend
is unavailable, key resolution silently falls back to the environment/``.env``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
KEYRING_SERVICE = "mllm-annotator"
KEYRING_USERNAME = "gemini-api-key"


class ConfigError(Exception):
    """Raised when user-provided inputs are inconsistent or incomplete."""


def load_env_file(path: Path) -> None:
    """Load ``KEY=VALUE`` lines from *path* into os.environ (real env wins)."""
    if not path.exists() or not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _keyring() -> Any | None:
    """Return the keyring module, or None if it (or its backend) is unusable."""
    try:
        import keyring
    except Exception:
        return None
    return keyring


def _keyring_get() -> str | None:
    kr = _keyring()
    if kr is None:
        return None
    try:
        return kr.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
    except Exception:
        return None


def get_api_key() -> str:
    """Return the Gemini API key, or raise ConfigError with guidance."""
    load_env_file(Path.cwd() / ".env")
    for var in ENV_VARS:
        value = os.environ.get(var)
        if value:
            return value
    stored = _keyring_get()
    if stored:
        return stored
    raise ConfigError(
        "No Gemini API key found. Set GEMINI_API_KEY (or GOOGLE_API_KEY), add it "
        "to a .env file, or save it in the app (the 'API Key' button)."
    )


def store_api_key(key: str) -> None:
    """Persist *key* in the OS keyring."""
    kr = _keyring()
    if kr is None:
        raise ConfigError(
            "Cannot save the API key: the 'keyring' package or its OS backend is "
            "unavailable. Set GEMINI_API_KEY or use a .env file instead."
        )
    try:
        kr.set_password(KEYRING_SERVICE, KEYRING_USERNAME, key)
    except Exception as exc:  # noqa: BLE001 - surface backend failures clearly.
        raise ConfigError(f"Could not save the API key to the keyring: {exc}") from exc


def clear_api_key() -> None:
    """Remove any key stored in the OS keyring (best effort)."""
    kr = _keyring()
    if kr is None:
        return
    try:
        kr.delete_password(KEYRING_SERVICE, KEYRING_USERNAME)
    except Exception:
        pass
