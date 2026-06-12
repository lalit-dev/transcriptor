# Video Transcriber & Lecture Notes Generator

`transcribe_videos.py` turns a folder of videos into transcripts, subtitles, and
illustrated Markdown lecture notes. It runs fully offline using
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) — no API key needed.

For each video it produces:

| Output | Location | Description |
|--------|----------|-------------|
| `<name>.txt` | `transcripts/` | Plain-text transcript |
| `<name>.srt` | `subtitles/` | Timestamped subtitles (for captions) |
| `<name>.notes.md` | `notes/` | Lecture notes: each slide screenshot followed by what was said while it was on screen |
| `<name>_frames/` | `notes/` | The screenshots referenced by the notes |

---

## 1. Setup (one time)

Install Python dependencies:

```bash
pip install faster-whisper
```

Install **ffmpeg** (used for audio extraction and screenshots) and make sure it
is on your `PATH`:

- **macOS:** `brew install ffmpeg`
- **Ubuntu/Debian:** `sudo apt install ffmpeg`
- **Windows:** download from <https://ffmpeg.org/download.html>

> On the first run the chosen Whisper model is downloaded from Hugging Face
> (a one-time download, cached in `~/.cache/huggingface`). If you see a
> `set a HF_TOKEN` warning, it is harmless — the model still downloads. To
> silence it, create a free read token at
> <https://huggingface.co/settings/tokens> and `export HF_TOKEN=...`.

---

## 2. Basic usage

Point the script at a folder of videos:

```bash
python transcribe_videos.py "/path/to/videos"
```

By default, outputs are written into `transcripts/`, `subtitles/`, and `notes/`
subfolders **next to the videos**. Supported video types: `.mp4 .mov .mkv .avi
.webm .flv .wmv .m4v .mpeg .mpg .3gp .ts`.

---

## 3. Resuming

The script is safe to interrupt (Ctrl+C). Each output is written to a temporary
file and renamed into place only when complete, and a video is skipped only when
**all** of its expected outputs already exist. Just **re-run the same command**
to pick up where it stopped — finished videos are skipped, the rest continue.

Use `--overwrite` to force everything to be regenerated from scratch.

---

## 4. All options

| Flag | Default | What it does |
|------|---------|--------------|
| `source` | *(required)* | Folder containing the videos. |
| `-o`, `--output DIR` | next to each video | Base output folder. Still sorted into `transcripts/`, `subtitles/`, `notes/`. |
| `--model NAME` | `small` | Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3`. Bigger = more accurate but slower. |
| `--lang CODE` | auto-detect | Force a language (e.g. `en`, `es`, `hi`). |
| `--recursive` | off | Also search subfolders for videos. |
| `--overwrite` | off | Re-process videos even if outputs already exist. |
| `--device NAME` | `auto` | Compute device: `auto`, `cpu`, or `cuda` (GPU). |
| `--no-notes` | off | Skip screenshots + Markdown notes; produce only `.txt` and `.srt`. |
| `--scene-threshold N` | adaptive | Screenshot sensitivity, `0`–`1`. Default picks a threshold from each video's own change profile. Lower = more screenshots. |
| `--interval N` | off | Capture a screenshot every `N` seconds instead of on scene change. |

See `python transcribe_videos.py --help` for the same list in the terminal.

---

## 5. Modes & examples

**Default — transcripts, subtitles, and notes with auto screenshots**

```bash
python transcribe_videos.py "/path/to/Course"
```

**Process a whole course tree (with subfolders)**

```bash
python transcribe_videos.py "/path/to/Courses" --recursive
```

**Higher accuracy (slower)**

```bash
python transcribe_videos.py "/path/to/Course" --model medium
```

**Transcripts only — no screenshots or notes (fastest)**

```bash
python transcribe_videos.py "/path/to/Course" --no-notes
```

**More screenshots** (lower threshold captures subtler slide changes)

```bash
python transcribe_videos.py "/path/to/Course" --scene-threshold 0.04
```

**Fixed-interval screenshots** (one frame every 30 seconds, ignores scene detection)

```bash
python transcribe_videos.py "/path/to/Course" --interval 30
```

**Collect all output in one folder instead of beside the videos**

```bash
python transcribe_videos.py "/path/to/Course" -o "/path/to/output"
```

**Force a full redo**

```bash
python transcribe_videos.py "/path/to/Course" --overwrite
```

---

## 6. How screenshots are chosen

For slide-style lectures (the default), the script scans the whole video once at
1 fps, measures how much each second differs from the previous one, and picks a
threshold from that video's own distribution (median + 8×MAD). This catches real
slide changes — page switches, scrolls, new writing — while ignoring steady
motion like a webcam corner or cursor. Detected frames are then captured at full
resolution, kept at least 2 seconds apart, and capped at 300 per video.

If detection misses changes in a particular video, lower `--scene-threshold`
(e.g. `0.04`) for more frames, raise it for fewer, or switch to `--interval` for
a fixed cadence.

---

## 7. Troubleshooting

- **"ffmpeg not found"** — install ffmpeg and ensure it's on your `PATH`.
- **"faster-whisper not installed"** — run `pip install faster-whisper`.
- **Seems stuck at "Loading model..."** — it's downloading the model on first
  run. Watch `du -sh ~/.cache/huggingface/hub` grow, or use a smaller `--model`.
- **Too many / too few screenshots** — tune `--scene-threshold` or use `--interval`.
- **Images don't show in notes** — the notes use relative, URL-encoded paths;
  keep the `notes/` folder and its `*_frames/` subfolders together.
