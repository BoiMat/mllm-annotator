#!/usr/bin/env python3
"""Resumable Gemini media embedder.

Scans a folder of audio or image files, embeds each one with the Gemini
Embedding API, writes results to a JSONL file (one record per file), and
supports resuming an interrupted run by skipping already-embedded files.

Each JSONL record::

    {"filename": "relative/path.wav", "row": {"manual_label": "cough", ...},
     "embedding": [...]}

``row`` holds the matching CSV columns (empty when no CSV); any of them can be
chosen to color the projection. Use ``visualize_embeddings()`` to project the
saved embeddings to 2-D via UMAP and get back a matplotlib Figure for display.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .config import get_api_key
from .core import (
    RateLimitReached,
    is_rate_limit_error,
    is_transient_error,
    load_jsonl_by_filename,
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
    """Construct a google-genai client for embedding, using the configured key."""
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is not installed. Run: pip install mllm-annotator"
        ) from exc
    return genai.Client(api_key=get_api_key())


def discover_files(folder: Path, media_type: str, recursive: bool) -> list[Path]:
    """Return embeddable files of *media_type* in *folder*, sorted by key."""
    extensions = ALL_AUDIO_EXTENSIONS if media_type == "audio" else ALL_IMAGE_EXTENSIONS
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in extensions]
    return sorted(files, key=lambda p: str(p.relative_to(folder)).lower())


def file_key(path: Path, folder: Path, recursive: bool) -> str:
    """Return the stable key for *path*: relative POSIX path if recursive, else name."""
    return path.relative_to(folder).as_posix() if recursive else path.name


def ffmpeg_available() -> bool:
    """Return True if an ``ffmpeg`` binary is callable on the PATH."""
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
        # ── Guard: audio too long (check before any conversion work) ─────────
        if suffix in ALL_AUDIO_EXTENSIONS:
            duration = audio_duration_seconds(path)
            if duration is not None and duration > MAX_AUDIO_SECONDS:
                raise EmbedSkipped(
                    f"{path.name} is {duration:.0f}s (limit {MAX_AUDIO_SECONDS}s); skipping."
                )

        # ── Convert unsupported audio formats ────────────────────────────────
        if suffix not in EMBEDDABLE_AUDIO_EXTENSIONS and suffix in ALL_AUDIO_EXTENSIONS:
            if not ffmpeg_available():
                raise EmbedSkipped(f"ffmpeg not found; cannot convert {path.name}")
            tmp_path = convert_to_wav(path)
            actual_path, mime = tmp_path, "audio/wav"
        else:
            actual_path, mime = path, _MIME_TYPES.get(suffix, "application/octet-stream")

        raw_bytes = actual_path.read_bytes()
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
    return load_jsonl_by_filename(path)


def load_rows_lenient(labels_csv: Path, keys: set[str]) -> dict[str, dict[str, str]]:
    """Best-effort multi-column label loader for embeddings.

    Reads a CSV whose only required column is ``filename`` and returns
    ``{filename: {column: value}}`` for filenames that match a discovered file.
    Unlike :func:`mllm_annotator.core.load_rows`, an imperfect CSV is not fatal:
    unmatched rows are ignored and files without a row stay unlabeled. Any
    non-filename column can later be chosen to color the UMAP projection.
    """
    if not labels_csv.exists() or not labels_csv.is_file():
        return {}
    rows: dict[str, dict[str, str]] = {}
    with labels_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if "filename" not in fieldnames:
            return {}
        columns = [c for c in fieldnames if c != "filename"]
        for row in reader:
            filename = (row.get("filename") or "").strip()
            if filename in keys:
                rows[filename] = {c: (row.get(c) or "") for c in columns}
    return rows


def append_embedding_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one embedding record as a line to *path* (creating parents)."""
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
    """Persist UMAP 2-D coordinates alongside filenames.

    Coloring is applied dynamically from each record's metadata at draw time,
    so only the coordinates (keyed by filename order) are cached here.
    """
    data = [
        {
            "filename": r.get("filename", ""),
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


def record_color_value(record: dict[str, Any], color_by: str | None) -> str:
    """Return the value used to color *record*, for the chosen column.

    Reads ``record["row"][color_by]`` for the new multi-column format and falls
    back to a legacy top-level ``record["label"]`` when present. Returns an
    empty string when there is nothing to color by.
    """
    row = record.get("row")
    if color_by and isinstance(row, dict):
        return (row.get(color_by) or "").strip()
    if not color_by and "label" in record:
        return (record.get("label") or "").strip()
    return ""


def visualize_embeddings(
    records: list[dict[str, Any]],
    *,
    color_by: str | None = None,
    cache_path: Path | None = None,
    umap_random_state: int = 42,
) -> "matplotlib.figure.Figure":  # type: ignore[name-defined]  # noqa: F821
    """Project *records* to 2-D UMAP and return a matplotlib Figure.

    Points are colored by ``record["row"][color_by]`` (the chosen CSV column);
    when *color_by* is None there is a single, uncolored group.

    If *cache_path* is provided and a valid cache exists with the same number
    of points, the cached coordinates are reused (no UMAP recomputation), so
    switching the color column is cheap. New coordinates are saved to
    *cache_path* after computation.

    The returned figure carries a ``_hover_artists`` attribute: a list of
    ``(PathCollection, [filename, ...])`` pairs, so a GUI can map a hovered
    point back to its source file.
    """
    import matplotlib
    import numpy as np
    from matplotlib.figure import Figure

    filenames = [r.get("filename", "") for r in records]
    labels = [record_color_value(r, color_by) for r in records]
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
        # numba (via pynndescent/umap) fails when its cache path exceeds
        # Windows' 260-char limit; force a short cache dir before importing.
        os.environ.setdefault(
            "NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "numba_cache")
        )
        import umap  # type: ignore[import-untyped]  # only import when needed (slow JIT)
        matrix = np.array([r["embedding"] for r in records], dtype=np.float32)
        reducer = umap.UMAP(n_components=2, random_state=umap_random_state)
        coords = reducer.fit_transform(matrix)  # shape (n, 2)
        if cache_path is not None:
            save_umap_coords(cache_path, records, coords)

    unique_labels = sorted(set(labels))
    # tab20 is a qualitative palette; index it discretely (wrapping past 20) so
    # categories get distinct swatches instead of an interpolated gradient.
    cmap = matplotlib.colormaps["tab20"]
    color_map = {lbl: cmap(i % 20) for i, lbl in enumerate(unique_labels)}

    # Build the figure without pyplot so it is not tracked in global state
    # (no leak across repeated visualizations, and safe to build off-thread).
    fig = Figure(figsize=(9, 7), layout="tight")
    ax = fig.add_subplot(111)

    hover_artists: list[tuple[Any, list[str]]] = []
    for lbl in unique_labels:
        mask = [i for i, l in enumerate(labels) if l == lbl]
        scatter = ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=22,
            color=color_map[lbl],
            label=lbl if lbl else "(no value)",
            alpha=0.85,
        )
        hover_artists.append((scatter, [filenames[i] for i in mask]))

    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    title = "Gemini Embedding Projection (2-D UMAP)"
    if color_by:
        title += f" — colored by {color_by}"
    ax.set_title(title)

    # Show a legend only when it is actually useful: there is more than one
    # group, the values are not all empty, and there are few enough to fit.
    meaningful = [lbl for lbl in unique_labels if lbl]
    if meaningful and len(unique_labels) > 1 and len(unique_labels) <= 20:
        ax.legend(loc="best", fontsize=8, markerscale=1.5, framealpha=0.6)
    elif len(unique_labels) > 20:
        ax.text(
            0.99, 0.01,
            f"{len(unique_labels)} distinct values (legend hidden)",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="gray",
        )

    fig._hover_artists = hover_artists  # type: ignore[attr-defined]
    return fig
