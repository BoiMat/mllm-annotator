#!/usr/bin/env python3
"""Resumable Gemini media annotator for folders of audio or image files.

This module is the engine shared by the CLI (:func:`main`) and the GUI. The
high-level flow is:

1. Discover media files and (optionally) load a metadata CSV (:func:`load_rows`).
2. Design an *annotation spec* once per run — a rewritten instruction, which CSV
   columns to pass, and the output fields — via :func:`design_annotation_spec`,
   then persist it in the state file so resumes stay consistent.
3. Annotate each file with the per-file structured prompt
   (:func:`output_prompt`) and the spec's compiled JSON schema
   (:func:`compile_output_schema`), appending one record per file to a JSONL.

Progress lives in a JSON state file so an interrupted or rate-limited run can be
resumed by re-running the same command; already-processed files are skipped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import ConfigError, get_api_key


DEFAULT_PROCESS_MODEL = "gemini-3.1-flash-lite"
DEFAULT_REWRITE_MODEL = "gemini-3.5-flash"

IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".heic",
    ".heif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

AUDIO_EXTENSIONS = {
    ".aac",
    ".aif",
    ".aiff",
    ".flac",
    ".m4a",
    ".mp3",
    ".oga",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}

# Output-field types the annotator may request (mapped to a Gemini JSON schema).
ALLOWED_FIELD_TYPES = {"string", "number", "integer", "boolean"}

# Fallback output fields used when no CSV/spec design applies or a design fails.
DEFAULT_OUTPUT_FIELDS: list[dict[str, Any]] = [
    {
        "name": "annotation",
        "type": "string",
        "description": "The requested caption, classification, label, or answer.",
    },
    {
        "name": "confidence",
        "type": "number",
        "description": "Confidence between 0.0 and 1.0.",
    },
    {
        "name": "notes",
        "type": "string",
        "description": "Short evidence, caveats, or uncertainty.",
    },
]

# JSON schema the rewrite model must fill in when designing an annotation spec.
DESIGN_META_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "instruction": {
            "type": "string",
            "description": "Rewritten instruction sent to the per-file annotator.",
        },
        "input_columns": {
            "type": "array",
            "description": "CSV columns to pass per sample, with how each should be used.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "optional": {"type": "boolean"},
                },
                "required": ["name", "description", "optional"],
            },
        },
        "output_fields": {
            "type": "array",
            "description": "Fields the annotator must return per sample.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["string", "number", "integer", "boolean"],
                    },
                    "enum_values": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Allowed string values; only valid when type=string.",
                    },
                    "description": {"type": "string"},
                },
                "required": ["name", "type", "description"],
            },
        },
    },
    "required": ["instruction", "input_columns", "output_fields"],
}


@dataclass(frozen=True)
class MediaItem:
    """One media file to annotate, paired with its CSV metadata row.

    ``key`` is the stable identifier used in the state/results files (the file
    name, or the relative POSIX path for recursive scans). ``row`` holds the
    matching CSV columns and is an empty dict when there is no CSV.
    """

    path: Path
    key: str
    row: dict[str, str] = field(default_factory=dict)


class RateLimitReached(Exception):
    """Raised when a Gemini request hits a quota/rate limit."""


# ── Small utilities ─────────────────────────────────────────────────────────


def now_iso() -> str:
    """Return the current local time as an ISO-8601 string (second precision)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def today_key() -> str:
    """Return today's local date as an ISO string, used to key daily counters."""
    return datetime.now().astimezone().date().isoformat()


def instruction_hash(instruction: str) -> str:
    """Return a SHA-256 hex digest of *instruction* (used to detect changes)."""
    return hashlib.sha256(instruction.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write *payload* as pretty JSON, atomically (write to .tmp, then replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)


def load_state(path: Path) -> dict[str, Any]:
    """Load the JSON state file, or return a fresh skeleton if it is absent."""
    if not path.exists():
        return {
            "version": 1,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "processed": {},
            "daily_counts": {},
            "rewrite_daily_counts": {},
        }
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: Path, state: dict[str, Any]) -> None:
    """Stamp ``updated_at`` and persist *state* atomically."""
    state["updated_at"] = now_iso()
    atomic_write_json(path, state)


def make_client() -> Any:
    """Construct a google-genai client using the configured API key."""
    try:
        from google import genai
    except ImportError as exc:
        raise ConfigError(
            "The google-genai package is not installed. Run: pip install mllm-annotator"
        ) from exc
    return genai.Client(api_key=get_api_key())


def media_extensions(media_type: str) -> set[str]:
    """Return the set of file extensions accepted for *media_type*."""
    if media_type == "image":
        return IMAGE_EXTENSIONS
    if media_type == "audio":
        return AUDIO_EXTENSIONS
    raise ConfigError(f"Unsupported media type: {media_type}")


def discover_media(input_folder: Path, media_type: str, recursive: bool) -> list[Path]:
    """Return media files of *media_type* in *input_folder*, sorted by key."""
    if not input_folder.exists() or not input_folder.is_dir():
        raise ConfigError(f"Input folder does not exist or is not a folder: {input_folder}")

    extensions = media_extensions(media_type)
    iterator = input_folder.rglob("*") if recursive else input_folder.iterdir()
    files = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in extensions
    ]
    return sorted(files, key=lambda path: str(path.relative_to(input_folder)).lower())


def item_key(path: Path, input_folder: Path, recursive: bool) -> str:
    """Return the stable key for *path*: relative POSIX path if recursive, else name."""
    if recursive:
        return path.relative_to(input_folder).as_posix()
    return path.name


def load_rows(
    labels_csv: Path | None, expected_keys: set[str]
) -> dict[str, dict[str, str]]:
    """Return {filename -> {column: value}} for every row in *labels_csv*.

    Only the ``filename`` column is required. Other columns are passed through
    verbatim; empty cells are kept as empty strings. Each media file must have
    exactly one row (a mismatch with *expected_keys* raises ``ConfigError``).
    """
    if labels_csv is None:
        return {}
    if not labels_csv.exists() or not labels_csv.is_file():
        raise ConfigError(f"Labels CSV does not exist: {labels_csv}")

    rows: dict[str, dict[str, str]] = {}
    with labels_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if "filename" not in fieldnames:
            raise ConfigError("Labels CSV is missing required column: filename")

        for line_number, raw_row in enumerate(reader, start=2):
            filename = (raw_row.get("filename") or "").strip()
            if not filename:
                raise ConfigError(f"Labels CSV has an empty filename at line {line_number}.")
            if filename in rows:
                raise ConfigError(f"Labels CSV has duplicate filename: {filename}")
            rows[filename] = {
                col: (raw_row.get(col) or "") for col in fieldnames if col != "filename"
            }

    missing = sorted(expected_keys - set(rows))
    extra = sorted(set(rows) - expected_keys)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append("missing CSV rows for: " + ", ".join(missing[:10]))
        if extra:
            details.append(
                "CSV rows without matching media files: " + ", ".join(extra[:10])
            )
        if len(missing) > 10 or len(extra) > 10:
            details.append("only the first 10 mismatches are shown")
        raise ConfigError(
            "Labels CSV must contain exactly one row per media file; "
            + "; ".join(details)
        )

    return rows


def csv_columns(labels_csv: Path | None) -> list[str]:
    """Return the non-filename column names of *labels_csv* in source order."""
    if labels_csv is None:
        return []
    with labels_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
    return [name for name in fieldnames if name != "filename"]


def csv_sample_rows(labels_csv: Path | None, n: int = 5) -> list[dict[str, str]]:
    """Return up to *n* CSV rows verbatim (including the filename column).

    These rows are shown to the rewrite model so it can design a spec grounded
    in the actual data.
    """
    if labels_csv is None:
        return []
    rows: list[dict[str, str]] = []
    with labels_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            rows.append({k: (v or "") for k, v in raw_row.items()})
            if len(rows) >= n:
                break
    return rows


def configure_state(
    state: dict[str, Any],
    *,
    input_folder: Path,
    media_type: str,
    raw_instruction: str,
    labels_csv: Path | None,
    process_model: str,
    rewrite_model: str,
    state_path: Path,
    recursive: bool = False,
) -> None:
    """Record this run's configuration in *state*, guarding against reuse.

    If the state file already exists and a core parameter (instruction, input
    folder, media type, or labels CSV) differs from what was saved, this raises
    ``ConfigError`` rather than silently mixing two runs in one file.
    """
    current_hash = instruction_hash(raw_instruction)
    saved_hash = state.get("instruction_hash")
    saved_folder = state.get("input_folder")
    saved_media_type = state.get("media_type")
    saved_labels_csv = state.get("labels_csv")

    labels_csv_value = str(labels_csv.resolve()) if labels_csv else None
    if state_path.exists():
        mismatches = []
        if saved_hash and saved_hash != current_hash:
            mismatches.append("instruction")
        if saved_folder and saved_folder != str(input_folder.resolve()):
            mismatches.append("input folder")
        if saved_media_type and saved_media_type != media_type:
            mismatches.append("media type")
        # `labels_csv` can legitimately be None (no CSV), so a truthiness guard
        # is not enough; only compare when a prior run actually configured it.
        # (A state file written only by the GUI's Approve step has the spec but
        # no run config yet, so it must not be treated as a different run.)
        if "labels_csv" in state and saved_labels_csv != labels_csv_value:
            mismatches.append("labels CSV")
        if mismatches:
            joined = ", ".join(mismatches)
            raise ConfigError(
                f"Existing state file belongs to a different run ({joined}). "
                f"Use a different --state-file or remove {state_path}."
            )

    state.update(
        {
            "input_folder": str(input_folder.resolve()),
            "media_type": media_type,
            "instruction_hash": current_hash,
            "raw_instruction": raw_instruction,
            "labels_csv": labels_csv_value,
            "process_model": process_model,
            "rewrite_model": rewrite_model,
            "recursive": bool(recursive),
        }
    )


# ── Gemini response handling ──────────────────────────────────────────────────


def response_text(response: Any) -> str:
    """Return the text body of a google-genai response (best-effort)."""
    text = getattr(response, "text", None)
    if text is not None:
        return str(text)
    return str(response)


def usage_metadata(response: Any) -> dict[str, Any] | None:
    """Return the response's token-usage metadata as a plain dict, if present."""
    metadata = getattr(response, "usage_metadata", None)
    if metadata is None:
        return None
    if hasattr(metadata, "model_dump"):
        return metadata.model_dump(mode="json")
    if hasattr(metadata, "to_json_dict"):
        return metadata.to_json_dict()
    if isinstance(metadata, dict):
        return metadata
    return json.loads(json.dumps(metadata, default=str))


def parse_json_response(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a JSON object from *text*, tolerating ```` ``` ```` code fences.

    Returns ``(obj, None)`` on success or ``(None, error_message)`` on failure.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, str(exc)
    if not isinstance(parsed, dict):
        return None, "Gemini returned valid JSON, but not a JSON object."
    return parsed, None


def http_status_code(exc: Exception) -> int | None:
    """Best-effort HTTP status code from a google-genai SDK error."""
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def is_rate_limit_error(exc: Exception) -> bool:
    """True if *exc* looks like a quota/rate-limit error (HTTP 429 or markers)."""
    if http_status_code(exc) == 429:
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "resource_exhausted",
            "rate limit",
            "quota",
            "requests per day",
            "too many requests",
        )
    )


def is_transient_error(exc: Exception) -> bool:
    """True if *exc* looks transient (5xx or unavailable/deadline/timeout)."""
    if http_status_code(exc) in (500, 502, 503, 504):
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in ("unavailable", "deadline", "timeout")
    )


def generate_with_retries(
    call,
    *,
    max_retries: int,
    base_sleep_seconds: float,
) -> Any:
    """Run *call*, retrying transient errors with exponential backoff.

    Rate-limit errors are re-raised immediately as ``RateLimitReached`` so the
    caller can stop and save state; other non-transient errors propagate as-is.
    """
    attempt = 0
    while True:
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - SDK exception classes vary by version.
            if is_rate_limit_error(exc):
                raise RateLimitReached(str(exc)) from exc
            if attempt >= max_retries or not is_transient_error(exc):
                raise
            sleep_seconds = base_sleep_seconds * (2**attempt)
            print(
                f"Transient Gemini error; retrying in {sleep_seconds:.1f}s "
                f"({attempt + 1}/{max_retries}).",
                file=sys.stderr,
            )
            time.sleep(sleep_seconds)
            attempt += 1


# ── Annotation spec: design, validation, compilation ──────────────────────────


def design_annotation_spec(
    client: Any,
    *,
    raw_instruction: str,
    media_type: str,
    columns: list[str],
    sample_rows: list[dict[str, str]],
    rewrite_model: str,
    max_retries: int,
    base_sleep_seconds: float,
) -> dict[str, Any]:
    """Ask the rewrite model to design the annotation spec for a run.

    Given the raw instruction and a CSV preview, returns a dict with
    ``instruction``, ``input_columns`` and ``output_fields`` (see
    :data:`DESIGN_META_SCHEMA`). Raises ``RuntimeError`` if the model does not
    return valid JSON; callers typically fall back to :func:`default_spec`.
    """
    csv_block: str
    if columns:
        sample_lines = [", ".join(f"{k}={v!r}" for k, v in row.items()) for row in sample_rows]
        sample_text = "\n".join(f"- {line}" for line in sample_lines) or "(no rows shown)"
        csv_block = (
            f"A labels CSV is provided. Non-filename columns: {', '.join(columns)}.\n"
            f"Sample rows (first {len(sample_rows)}):\n{sample_text}"
        )
    else:
        csv_block = "No labels CSV is provided; the run uses the media file alone."

    prompt = f"""
You are designing an automatic data-labeling task that will run on a folder of
{media_type} files. The annotator processes one media file at a time, plus
optionally one row of metadata for that file.

Your job is to return a JSON object with three keys:
- "instruction": a clear, specific rewritten instruction for the per-file
  annotator. Keep the user's intent, domain details, language names, labels,
  and constraints. Do not add labels or requirements the user did not ask for.
  Do not include any output-format text in the instruction itself.
- "input_columns": which of the CSV's non-filename columns to pass to the
  annotator per sample, with a short description of how each should be used.
  Mark a column "optional": true if some rows may have it empty.
- "output_fields": the list of fields the annotator must return per sample.
  Honor any output fields, labels, or label sets the user named explicitly.
  When the instruction implies a closed set of strings (e.g. "labels are X,
  Y, Z"), include them as enum_values on a string field. Default to also
  emitting a "confidence" (number, 0..1) and a short "notes" (string) field
  unless the instruction conflicts with that.

Use concise snake_case field names and one-line descriptions. Keep the field
set small and focused on what the user asked for. Allowed output_fields
types: string, number, integer, boolean. enum_values applies only to
type=string.

User instruction:
{raw_instruction}

CSV info:
{csv_block}

Return only the JSON object — no prose, no markdown fences.
""".strip()

    config = {
        "response_mime_type": "application/json",
        "response_schema": DESIGN_META_SCHEMA,
    }
    response = generate_with_retries(
        lambda: client.models.generate_content(
            model=rewrite_model, contents=prompt, config=config
        ),
        max_retries=max_retries,
        base_sleep_seconds=base_sleep_seconds,
    )
    text = response_text(response)
    parsed, parse_error = parse_json_response(text)
    if parsed is None:
        raise RuntimeError(f"Spec design returned invalid JSON: {parse_error}")
    return parsed


def validate_spec(spec: Any, available_columns: set[str]) -> str | None:
    """Return None if *spec* is a usable annotation spec, else an error string.

    Checks instruction text, input-column references (against
    *available_columns* when non-empty), and output-field names/types/enums.
    """
    if not isinstance(spec, dict):
        return "spec is not a JSON object"
    instruction = spec.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        return "instruction must be a non-empty string"
    input_columns = spec.get("input_columns")
    if not isinstance(input_columns, list):
        return "input_columns must be a list"
    seen_inputs: set[str] = set()
    for entry in input_columns:
        if not isinstance(entry, dict):
            return "each input_columns entry must be an object"
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            return "input_columns entry needs a non-empty 'name'"
        if name in seen_inputs:
            return f"duplicate input column: {name}"
        if available_columns and name not in available_columns:
            return f"input column {name!r} is not in the CSV"
        seen_inputs.add(name)
    output_fields = spec.get("output_fields")
    if not isinstance(output_fields, list) or not output_fields:
        return "output_fields must be a non-empty list"
    seen_outputs: set[str] = set()
    for field_def in output_fields:
        if not isinstance(field_def, dict):
            return "each output_fields entry must be an object"
        name = field_def.get("name")
        if not isinstance(name, str) or not name:
            return "output_fields entry needs a non-empty 'name'"
        if name in seen_outputs:
            return f"duplicate output field: {name}"
        seen_outputs.add(name)
        ftype = field_def.get("type")
        if ftype not in ALLOWED_FIELD_TYPES:
            return f"output field {name!r} has unsupported type {ftype!r}"
        enum_values = field_def.get("enum_values")
        if enum_values is not None:
            if ftype != "string":
                return f"enum_values only valid for string fields ({name})"
            if not isinstance(enum_values, list) or not enum_values:
                return f"enum_values for {name} must be a non-empty list"
            for value in enum_values:
                if not isinstance(value, str):
                    return f"enum_values for {name} must be strings"
    return None


def default_spec(raw_instruction: str, columns: list[str]) -> dict[str, Any]:
    """Build a fallback spec: instruction as-is, all columns, default fields."""
    return {
        "instruction": raw_instruction,
        "input_columns": [
            {"name": col, "description": col, "optional": True} for col in columns
        ],
        "output_fields": [dict(field_def) for field_def in DEFAULT_OUTPUT_FIELDS],
    }


def compile_output_schema(output_fields: list[dict[str, Any]]) -> dict[str, Any]:
    """Compile *output_fields* into a Gemini ``response_schema`` JSON object.

    Field order is preserved (it drives the GUI result columns); string fields
    with ``enum_values`` become a constrained ``enum``; all fields are required.
    """
    properties: dict[str, Any] = {}
    required: list[str] = []
    for field_def in output_fields:
        name = field_def["name"]
        ftype = field_def["type"]
        prop: dict[str, Any] = {"type": ftype}
        description = field_def.get("description")
        if description:
            prop["description"] = description
        enum_values = field_def.get("enum_values")
        if ftype == "string" and enum_values:
            prop["enum"] = list(enum_values)
        properties[name] = prop
        required.append(name)
    return {"type": "object", "properties": properties, "required": required}


def rewrite_instruction(
    client: Any,
    *,
    raw_instruction: str,
    rewrite_model: str,
    max_retries: int,
    base_sleep_seconds: float,
) -> str:
    """Legacy text-only instruction rewrite (kept for compatibility).

    Superseded by :func:`design_annotation_spec`, which also designs the output
    schema; retained for callers that only need the rewritten text.
    """
    prompt = f"""
Rewrite the user's media annotation instruction into a clear, specific prompt for an
automatic data labeling system.

Keep the user's intent, domain details, language names, and constraints. Do not add
new labels or requirements that the user did not ask for. The prompt will be used
with exactly one media file at a time and may include one optional CSV label or
transcription for that file.

Do not include any output format, JSON schema, bullets describing fields, or
instructions about how the final answer should be formatted. The application will
add its own structured output instructions separately.

Return only the rewritten instruction text.

User instruction:
{raw_instruction}
""".strip()

    response = generate_with_retries(
        lambda: client.models.generate_content(model=rewrite_model, contents=prompt),
        max_retries=max_retries,
        base_sleep_seconds=base_sleep_seconds,
    )
    rewritten = response_text(response).strip()
    if not rewritten:
        raise RuntimeError("Prompt rewrite returned an empty response.")
    return rewritten


def output_prompt(
    *,
    spec: dict[str, Any],
    media_type: str,
    filename: str,
    row: dict[str, str],
) -> str:
    """Render the per-file annotation prompt from a designed annotation spec.

    Includes the rewritten instruction, the selected CSV metadata for this file
    (empty values shown as ``(not provided)``), and the required output fields.
    """
    instruction = spec["instruction"]
    input_columns = spec.get("input_columns", [])
    output_fields = spec.get("output_fields", [])

    if input_columns:
        lines = []
        for entry in input_columns:
            name = entry["name"]
            description = entry.get("description", name)
            value = (row.get(name) or "").strip()
            shown = value if value else "(not provided)"
            lines.append(f"- {name} ({description}): {shown}")
        metadata_block = "Metadata for this file:\n" + "\n".join(lines)
    else:
        metadata_block = "No CSV metadata is provided for this file."

    field_lines = []
    for field_def in output_fields:
        name = field_def["name"]
        ftype = field_def["type"]
        description = field_def.get("description", "")
        enum_values = field_def.get("enum_values")
        suffix = ""
        if ftype == "string" and enum_values:
            suffix = f" Allowed values: {', '.join(repr(v) for v in enum_values)}."
        field_lines.append(f"- {name} ({ftype}): {description}{suffix}".rstrip())
    fields_block = "Return JSON with these fields:\n" + "\n".join(field_lines)

    return f"""
You are processing one {media_type} file for a resumable dataset annotation job.

File name:
{filename}

Task instruction:
{instruction}

If the task instruction contains its own output-format requirements, ignore them.
The JSON schema and field list below are the only output contract.

{metadata_block}

{fields_block}
""".strip()


# ── Per-file annotation ───────────────────────────────────────────────────────


def upload_file(client: Any, path: Path) -> Any:
    """Upload a local media file to the Gemini Files API."""
    return client.files.upload(file=str(path))


def delete_uploaded_file(client: Any, uploaded_file: Any) -> None:
    """Delete a previously uploaded file; warn but never fail the run on error."""
    file_name = getattr(uploaded_file, "name", None)
    if not file_name:
        return
    try:
        client.files.delete(name=file_name)
    except Exception as exc:  # noqa: BLE001 - cleanup should not fail the run.
        print(f"Warning: could not delete uploaded file {file_name}: {exc}", file=sys.stderr)


def annotate_item(
    client: Any,
    *,
    item: MediaItem,
    media_type: str,
    spec: dict[str, Any],
    process_model: str,
    max_retries: int,
    base_sleep_seconds: float,
    keep_uploaded_files: bool,
) -> dict[str, Any]:
    """Upload and annotate one media file, returning a JSONL-ready result record.

    The result carries the parsed structured ``response`` (per the spec's
    schema), the raw text, the file's CSV ``row``, and usage metadata. The
    uploaded file is deleted afterward unless *keep_uploaded_files* is set.
    """
    uploaded_file = generate_with_retries(
        lambda: upload_file(client, item.path),
        max_retries=max_retries,
        base_sleep_seconds=base_sleep_seconds,
    )
    raw_text = ""
    try:
        prompt = output_prompt(
            spec=spec,
            media_type=media_type,
            filename=item.key,
            row=item.row,
        )
        config = {
            "response_mime_type": "application/json",
            "response_schema": compile_output_schema(spec["output_fields"]),
        }
        response = generate_with_retries(
            lambda: client.models.generate_content(
                model=process_model,
                contents=[uploaded_file, prompt],
                config=config,
            ),
            max_retries=max_retries,
            base_sleep_seconds=base_sleep_seconds,
        )
        raw_text = response_text(response)
        parsed, parse_error = parse_json_response(raw_text)
        return {
            "filename": item.key,
            "source_path": str(item.path.resolve()),
            "media_type": media_type,
            "row": dict(item.row),
            "model": process_model,
            "processed_at": now_iso(),
            "response": parsed,
            "response_text": raw_text,
            "parse_error": parse_error,
            "usage_metadata": usage_metadata(response),
        }
    finally:
        if not keep_uploaded_files:
            delete_uploaded_file(client, uploaded_file)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Append one JSON record as a line to *path* (creating parents as needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_jsonl_by_filename(path: Path) -> dict[str, dict[str, Any]]:
    """Return {filename -> record} for every valid JSON line in *path*."""
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        filename = record.get("filename")
        if filename:
            records[str(filename)] = record
    return records


def ensure_annotation_spec(
    *,
    args: argparse.Namespace,
    client: Any,
    state: dict[str, Any],
    state_path: Path,
    columns: list[str],
    sample_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Return the run's annotation spec, designing and persisting it if needed.

    Reuses a valid spec already saved in *state*; otherwise designs one (or uses
    :func:`default_spec` when ``--no-rewrite`` is set, the daily limit is hit, or
    the design fails). Counts each design call against the rewrite daily limit.
    """
    saved = state.get("annotation_spec")
    if isinstance(saved, dict) and validate_spec(saved, set(columns)) is None:
        return saved

    if args.no_rewrite:
        spec = default_spec(args.instruction, columns)
        state["annotation_spec"] = spec
        state["rewrite_skipped"] = True
        save_state(state_path, state)
        return spec

    date = today_key()
    rewrite_counts = state.setdefault("rewrite_daily_counts", {})
    used_today = int(rewrite_counts.get(date, 0))
    if used_today >= args.rewrite_daily_limit:
        raise ConfigError(
            f"Rewrite daily limit reached for {date}: {used_today}/{args.rewrite_daily_limit}. "
            "Run again tomorrow or pass --no-rewrite to use the raw instruction."
        )

    print(f"Designing annotation spec with {args.rewrite_model}...")
    try:
        spec = design_annotation_spec(
            client,
            raw_instruction=args.instruction,
            media_type=args.media_type,
            columns=columns,
            sample_rows=sample_rows,
            rewrite_model=args.rewrite_model,
            max_retries=args.max_retries,
            base_sleep_seconds=args.retry_sleep,
        )
        error = validate_spec(spec, set(columns))
        if error is not None:
            print(
                f"Designed spec was invalid ({error}); falling back to default spec.",
                file=sys.stderr,
            )
            spec = default_spec(args.instruction, columns)
    except RateLimitReached:
        raise
    except Exception as exc:  # noqa: BLE001 - any other design failure → fallback.
        print(
            f"Spec design failed ({exc}); falling back to default spec.",
            file=sys.stderr,
        )
        spec = default_spec(args.instruction, columns)

    rewrite_counts[date] = used_today + 1
    state["annotation_spec"] = spec
    state["rewrite_skipped"] = False
    save_state(state_path, state)
    return spec


# ── CLI entry point ───────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for the annotator."""
    parser = argparse.ArgumentParser(
        description="Resumable Gemini annotator for folders of audio or image files."
    )
    parser.add_argument("--input-folder", required=True, type=Path)
    parser.add_argument("--media-type", required=True, choices=["audio", "image"])
    parser.add_argument("--instruction", required=True)
    parser.add_argument(
        "--labels-csv",
        type=Path,
        help=(
            "Optional CSV with arbitrary columns. Only 'filename' is required; "
            "every media file must have exactly one matching row. Other columns "
            "are passed to Gemini, which decides which to use and how."
        ),
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("runs/results.jsonl"),
        help="JSONL file where one result is appended per processed media file.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=Path("runs/state.json"),
        help="JSON state file used to resume processing across days.",
    )
    parser.add_argument("--process-model", default=DEFAULT_PROCESS_MODEL)
    parser.add_argument("--rewrite-model", default=DEFAULT_REWRITE_MODEL)
    parser.add_argument(
        "--daily-limit",
        type=int,
        default=500,
        help="Maximum number of processing requests to make per local day.",
    )
    parser.add_argument(
        "--rewrite-daily-limit",
        type=int,
        default=20,
        help="Maximum number of spec-design requests to make per local day.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Scan media files recursively. CSV filenames must then be relative paths.",
    )
    parser.add_argument(
        "--no-rewrite",
        action="store_true",
        help="Skip spec design; use a default schema and the instruction as-is.",
    )
    parser.add_argument(
        "--keep-uploaded-files",
        action="store_true",
        help="Do not delete files uploaded to Gemini after each request.",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and show the planned run without calling Gemini.",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    """Execute one annotation run from parsed CLI *args*; return an exit code."""
    input_folder = args.input_folder.resolve()
    state_path = args.state_file.resolve()
    output_path = args.output_file.resolve()
    labels_csv = args.labels_csv.resolve() if args.labels_csv else None

    if args.daily_limit < 1:
        raise ConfigError("--daily-limit must be at least 1.")
    if args.rewrite_daily_limit < 0:
        raise ConfigError("--rewrite-daily-limit cannot be negative.")

    media_paths = discover_media(input_folder, args.media_type, args.recursive)
    if not media_paths:
        raise ConfigError(f"No {args.media_type} files found in {input_folder}.")

    keyed = [(path, item_key(path, input_folder, args.recursive)) for path in media_paths]
    rows = load_rows(labels_csv, {key for _, key in keyed})
    items = [MediaItem(path=path, key=key, row=rows.get(key, {})) for path, key in keyed]
    columns = csv_columns(labels_csv)
    sample_rows = csv_sample_rows(labels_csv)

    state = load_state(state_path)
    configure_state(
        state,
        input_folder=input_folder,
        media_type=args.media_type,
        raw_instruction=args.instruction,
        labels_csv=labels_csv,
        process_model=args.process_model,
        rewrite_model=args.rewrite_model,
        state_path=state_path,
        recursive=args.recursive,
    )
    processed = state.setdefault("processed", {})
    pending = [item for item in items if item.key not in processed]

    print(f"Found {len(items)} {args.media_type} file(s).")
    print(f"Already processed: {len(items) - len(pending)}. Pending: {len(pending)}.")
    if labels_csv:
        print(f"Loaded CSV rows for all {len(rows)} file(s); columns: {', '.join(columns) or '(none)'}.")

    if args.dry_run:
        print("Dry run complete; no Gemini requests were made.")
        return 0

    client = make_client()
    spec = ensure_annotation_spec(
        args=args,
        client=client,
        state=state,
        state_path=state_path,
        columns=columns,
        sample_rows=sample_rows,
    )

    print("Annotation spec:")
    print(json.dumps(spec, indent=2, ensure_ascii=False))

    date = today_key()
    daily_counts = state.setdefault("daily_counts", {})
    processed_today = int(daily_counts.get(date, 0))
    remaining_today = args.daily_limit - processed_today
    if remaining_today <= 0:
        print(
            f"Daily processing limit already reached for {date}: "
            f"{processed_today}/{args.daily_limit}. Run again tomorrow."
        )
        return 0

    run_pending = pending[:remaining_today]
    if not run_pending:
        print("Nothing to process.")
        return 0

    print(
        f"Processing up to {len(run_pending)} file(s) today "
        f"with {args.process_model}."
    )

    for index, item in enumerate(run_pending, start=1):
        print(f"[{index}/{len(run_pending)}] {item.key}")
        try:
            result = annotate_item(
                client,
                item=item,
                media_type=args.media_type,
                spec=spec,
                process_model=args.process_model,
                max_retries=args.max_retries,
                base_sleep_seconds=args.retry_sleep,
                keep_uploaded_files=args.keep_uploaded_files,
            )
        except RateLimitReached as exc:
            save_state(state_path, state)
            print(
                "Gemini reported a rate/quota limit. State was saved; "
                "run the same command again later or tomorrow to resume.",
                file=sys.stderr,
            )
            print(str(exc), file=sys.stderr)
            return 0

        append_jsonl(output_path, result)
        processed[item.key] = {
            "processed_at": result["processed_at"],
            "output_file": str(output_path),
            "parse_error": result["parse_error"],
        }
        daily_counts[date] = int(daily_counts.get(date, 0)) + 1
        save_state(state_path, state)

    remaining = len(items) - len(processed)
    if remaining:
        print(f"Stopped after today's limit or pending slice. Remaining files: {remaining}.")
    else:
        print("All files processed.")
    print(f"Results: {output_path}")
    print(f"State: {state_path}")
    return 0


def main() -> int:
    """Parse arguments, run, and translate errors into process exit codes."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
