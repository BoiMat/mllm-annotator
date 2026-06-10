#!/usr/bin/env python3
"""Resumable Gemini media embedder.

Scans a folder of audio or image files, embeds each one with the Gemini
Embedding API, writes results to a JSONL file (one record per file), and
supports resuming an interrupted run by skipping already-embedded files.

Each JSONL record::

    {"filename": "relative/path.wav", "label": "cough", "embedding": [...]}

Use ``visualize_embeddings()`` to project the saved embeddings to 3-D via
UMAP and get back a matplotlib Figure for display.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Workaround: numba (used by pynndescent/umap) fails when the cache path
# exceeds Windows' 260-char limit. Force a short cache directory.
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "numba_cache"))

from gemini_annotator import (
    RateLimitReached,
    get_api_key,
    is_rate_limit_error,
    is_transient_error,
    load_labels,
)

# ── Constants ─────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "gemini-embedding-2"

EMBEDDABLE_AUDIO_EXTENSIONS: set[str] = {".mp3", ".wav", ".ogg", ".flac", ".m4a"}
EMBEDDABLE_IMAGE_EXTENSIONS: set[str] = {
    ".png", ".jpeg", ".jpg", ".webp", ".gif", ".bmp", ".tiff", ".tif",
    ".heic", ".heif",
}

# All extensions whose files we will *attempt* to embed (converting if needed)
ALL_AUDIO_EXTENSIONS: set[str] = EMBEDDABLE_AUDIO_EXTENSIONS | {
    ".aac", ".aif", ".aiff", ".oga", ".opus", ".webm",
}
ALL_IMAGE_EXTENSIONS: set[str] = EMBEDDABLE_IMAGE_EXTENSIONS

_MIME_TYPES: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".webm": "audio/webm",
    ".png": "image/png",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".heic": "image/heic",
    ".heif": "image/heif",
}

MAX_AUDIO_SECONDS = 180  # Gemini embedding API hard limit


# ── Exceptions ────────────────────────────────────────────────────────────────

class EmbedSkipped(Exception):
    """Raised when a file is intentionally skipped (too long, unsupported, …)."""


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_embed_client() -> Any:
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return genai.Client(api_key=get_api_key())


def discover_files(folder: Path, media_type: str, recursive: bool) -> list[Path]:
    extensions = ALL_AUDIO_EXTENSIONS if media_type == "audio" else ALL_IMAGE_EXTENSIONS
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in extensions]
    return sorted(files, key=lambda p: str(p.relative_to(folder)).lower())


def file_key(path: Path, folder: Path, recursive: bool) -> str:
    return path.relative_to(folder).as_posix() if recursive else path.name


def ffmpeg_available() -> bool:
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def convert_to_wav(path: Path) -> Path:
    """Convert *path* to a temporary WAV file using ffmpeg and return its path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    out = Path(tmp.name)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(path), str(out)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return out


def audio_duration_seconds(path: Path) -> float | None:
    """Return duration in seconds via ffprobe, or None if unavailable."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        return float(result.stdout.strip())
    except Exception:
        return None


# ── Core embedding call ───────────────────────────────────────────────────────

def embed_file(
    client: Any,
    path: Path,
    *,
    output_dimensionality: int = 768,
    max_retries: int = 3,
    base_sleep: float = 5.0,
) -> list[float]:
    """Embed a single file and return the embedding vector.

    Converts unsupported audio formats to WAV via ffmpeg.
    Raises ``EmbedSkipped`` for files that should be silently skipped.
    Raises ``RateLimitReached`` on quota errors.
    """
    from google.genai import types as genai_types  # type: ignore[import-untyped]

    suffix = path.suffix.lower()
    tmp_path: Path | None = None

    try:
        # ── Convert unsupported audio formats ────────────────────────────────
        if suffix not in EMBEDDABLE_AUDIO_EXTENSIONS and suffix in ALL_AUDIO_EXTENSIONS:
            if not ffmpeg_available():
                raise EmbedSkipped(f"ffmpeg not found; cannot convert {path.name}")
            tmp_path = convert_to_wav(path)
            actual_path, mime = tmp_path, "audio/wav"
        else:
            actual_path, mime = path, _MIME_TYPES.get(suffix, "application/octet-stream")

        # ── Guard: audio too long ────────────────────────────────────────────
        if suffix in ALL_AUDIO_EXTENSIONS:
            duration = audio_duration_seconds(actual_path)
            if duration is not None and duration > MAX_AUDIO_SECONDS:
                raise EmbedSkipped(
                    f"{path.name} is {duration:.0f}s (limit {MAX_AUDIO_SECONDS}s); skipping."
                )

        raw_bytes = actual_path.read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        part = genai_types.Part.from_bytes(data=raw_bytes, mime_type=mime)

        attempt = 0
        while True:
            try:
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=part,
                    config=genai_types.EmbedContentConfig(
                        output_dimensionality=output_dimensionality,
                    ),
                )
                return list(response.embeddings[0].values)
            except Exception as exc:
                if is_rate_limit_error(exc):
                    raise RateLimitReached(str(exc)) from exc
                if attempt >= max_retries or not is_transient_error(exc):
                    raise
                sleep = base_sleep * (2 ** attempt)
                print(
                    f"Transient error embedding {path.name}; retry in {sleep:.1f}s.",
                    file=sys.stderr,
                )
                time.sleep(sleep)
                attempt += 1
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


# ── JSONL persistence ─────────────────────────────────────────────────────────

def load_embeddings_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    """Return {filename → record} for every line in *path*."""
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = rec.get("filename")
        if key:
            records[str(key)] = rec
    return records


def append_embedding_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── Visualization ─────────────────────────────────────────────────────────────

def umap_cache_path(embeddings_path: Path) -> Path:
    """Return the path where UMAP coordinates are cached (sibling of JSONL)."""
    return embeddings_path.with_suffix(".umap.json")


def save_umap_coords(
    cache_path: Path,
    records: list[dict[str, Any]],
    coords: "numpy.ndarray",  # type: ignore[name-defined]  # noqa: F821
) -> None:
    """Persist UMAP 2-D coordinates alongside filenames and labels."""
    data = [
        {
            "filename": r.get("filename", ""),
            "label": r.get("label"),
            "x": float(coords[i, 0]),
            "y": float(coords[i, 1]),
        }
        for i, r in enumerate(records)
    ]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_umap_coords(cache_path: Path) -> list[dict[str, Any]] | None:
    """Load cached UMAP coordinates, or None if stale/missing."""
    if not cache_path.exists():
        return None
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def visualize_embeddings(
    records: list[dict[str, Any]],
    *,
    cache_path: Path | None = None,
    umap_random_state: int = 42,
) -> "matplotlib.figure.Figure":  # type: ignore[name-defined]  # noqa: F821
    """Project *records* to 2-D UMAP and return a matplotlib Figure.

    If *cache_path* is provided and a valid cache exists with the same number
    of points, the cached coordinates are reused (no UMAP recomputation).
    New coordinates are saved to *cache_path* after computation.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    filenames = [r.get("filename", "") for r in records]
    labels = [r.get("label") or "" for r in records]
    n = len(records)

    # Try loading cached coords (avoids expensive UMAP + numba JIT)
    coords = None
    if cache_path is not None:
        cached = load_umap_coords(cache_path)
        if cached is not None and len(cached) == n:
            # Verify filenames match (order matters)
            if [c["filename"] for c in cached] == filenames:
                coords = np.array([[c["x"], c["y"]] for c in cached], dtype=np.float32)

    if coords is None:
        import umap  # type: ignore[import-untyped]  # only import when needed (slow JIT)
        matrix = np.array([r["embedding"] for r in records], dtype=np.float32)
        reducer = umap.UMAP(n_components=2, random_state=umap_random_state)
        coords = reducer.fit_transform(matrix)  # shape (n, 2)
        if cache_path is not None:
            save_umap_coords(cache_path, records, coords)

    unique_labels = sorted(set(labels))
    cmap = plt.colormaps.get_cmap("tab20")
    color_map = {lbl: cmap(i / max(len(unique_labels) - 1, 1)) for i, lbl in enumerate(unique_labels)}

    fig, ax = plt.subplots(figsize=(9, 7))

    for lbl in unique_labels:
        mask = [i for i, l in enumerate(labels) if l == lbl]
        xs = coords[mask, 0]
        ys = coords[mask, 1]
        ax.scatter(
            xs, ys,
            s=22,
            color=color_map[lbl],
            label=lbl if lbl else "(no label)",
            alpha=0.85,
        )

    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("Gemini Embedding Projection (2-D UMAP)")

    if unique_labels != [""]:
        ax.legend(
            loc="best",
            fontsize=8,
            markerscale=1.5,
            framealpha=0.6,
        )

    fig.tight_layout()
    return fig
