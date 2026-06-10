# Gemini Annotator

A small resumable CLI for sending folders of audio or image files to Gemini for
automatic annotation.

## Setup

```powershell
uv sync
$env:GEMINI_API_KEY="your_api_key"
uv run gemini-annotator --help
```

`GOOGLE_API_KEY` also works if you prefer that environment variable name. You can
also put either key in a local `.env` file:

```text
GEMINI_API_KEY=your_api_key
```

`.env` is ignored by git.

## Desktop UI

Launch the local interface:

```powershell
uv run gemini-annotator-ui
```

The UI lets you browse for the data folder, choose audio or image mode, optionally
select a `filename,label` CSV, write the instruction, preview the file table, and
start or resume processing. It shows the rewritten prompt, updates each row as
Gemini responses arrive, and keeps using the same JSONL result/state files as the
CLI.

## CSV format

The optional labels CSV must contain exactly one row per media file and these
columns:

```csv
filename,label
audio_001.wav,expected transcription or label
audio_002.wav,another label
```

For `--recursive`, `filename` must be the relative path with forward slashes,
for example `speaker_a/audio_001.wav`.

## Examples

Horse cough annotation:

```powershell
uv run gemini-annotator `
  --input-folder "C:\data\horse_audio" `
  --media-type audio `
  --instruction "Annotate if the audio contains a horse cough or another sound such as the horse smacking the microphone." `
  --daily-limit 500
```

Swiss German transcription validation:

```powershell
uv run gemini-annotator `
  --input-folder "C:\data\swiss_german_audio" `
  --media-type audio `
  --labels-csv "C:\data\transcriptions.csv" `
  --instruction "Confirm whether the attached Swiss German audio matches the associated transcription. If it is wrong, rewrite the correct transcription." `
  --daily-limit 500
```

Image captioning:

```powershell
uv run gemini-annotator `
  --input-folder "C:\data\images" `
  --media-type image `
  --instruction "Caption the attached image." `
  --daily-limit 500
```

## Resume behavior

By default, results are appended to `runs/results.jsonl` and progress is saved in
`runs/state.json`. If the daily limit is reached or the API returns a quota/rate
limit, run the same command again later or the next day. Already processed files
are skipped.

The first run rewrites your natural-language instruction with `gemini-3.5-flash`
and stores it in the state file. The media files are processed with
`gemini-3.1-flash-lite`. Use `--no-rewrite` if you want to skip the rewrite call.

Before spending API calls, you can validate the folder and optional CSV:

```powershell
uv run gemini-annotator `
  --input-folder "C:\data\images" `
  --media-type image `
  --instruction "Caption the attached image." `
  --dry-run
```
