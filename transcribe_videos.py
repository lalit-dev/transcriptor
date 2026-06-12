#!/usr/bin/env python3
"""
Generate transcripts for all videos in a source folder.

Uses faster-whisper (free, runs locally/offline, no API key) to transcribe
audio extracted from video files. For each video it writes a plain-text
transcript (.txt) and a timestamped subtitle file (.srt).

Usage:
    python transcribe_videos.py SOURCE_DIR [-o OUTPUT_DIR] [--model MODEL]
                                [--lang LANG] [--recursive] [--overwrite]

Examples:
    python transcribe_videos.py ./videos
    python transcribe_videos.py ./videos -o ./transcripts --model small
    python transcribe_videos.py ./videos --recursive --model medium --lang en

First-run setup (one time):
    pip install faster-whisper
    # ffmpeg must be installed and on PATH:
    #   macOS:        brew install ffmpeg
    #   Ubuntu/Debian: sudo apt install ffmpeg
    #   Windows:      https://ffmpeg.org/download.html

Model sizes (accuracy vs. speed/RAM): tiny, base, small, medium, large-v3.
'small' is a good free default; 'medium' or 'large-v3' for best accuracy.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv",
    ".wmv", ".m4v", ".mpeg", ".mpg", ".3gp", ".ts",
}


def format_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format HH:MM:SS,mmm."""
    if seconds < 0:
        seconds = 0
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int((seconds - total_seconds) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_clock(seconds: float) -> str:
    """Convert seconds to a short HH:MM:SS clock for notes headings."""
    if seconds < 0:
        seconds = 0
    total = int(seconds)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def find_videos(source: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in source.glob(pattern)
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def write_outputs(segments, txt_path: Path, srt_path: Path,
                  total_duration: float = 0.0):
    """Write .txt and .srt files from whisper segments.

    Prints a live progress bar based on how far each segment's end time has
    advanced through the total audio duration. faster-whisper yields segments
    lazily, so progress reflects real transcription work as it happens.

    Writes to temporary files and renames them into place only after the full
    transcription completes, so an interrupted run never leaves a partial
    .txt/.srt that would later be mistaken for finished work.

    Returns (txt_path, srt_path, collected) where `collected` is a list of
    (start, end, text) tuples so the same segments can be reused for notes.
    """
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_tmp = txt_path.with_suffix(txt_path.suffix + ".part")
    srt_tmp = srt_path.with_suffix(srt_path.suffix + ".part")
    collected = []

    with txt_tmp.open("w", encoding="utf-8") as txt_f, \
            srt_tmp.open("w", encoding="utf-8") as srt_f:
        for i, seg in enumerate(segments, start=1):
            text = seg.text.strip()
            collected.append((seg.start, seg.end, text))
            # Plain text
            txt_f.write(text + "\n")
            # SRT block
            srt_f.write(f"{i}\n")
            srt_f.write(
                f"{format_timestamp(seg.start)} --> "
                f"{format_timestamp(seg.end)}\n"
            )
            srt_f.write(text + "\n\n")
            _print_progress(seg.end, total_duration, i)

    # Clear the progress line once done.
    if total_duration > 0:
        print("\r" + " " * 70 + "\r", end="", flush=True)

    # Atomic publish: rename completed temp files into their final names.
    import os
    os.replace(txt_tmp, txt_path)
    os.replace(srt_tmp, srt_path)

    return txt_path, srt_path, collected


def _scene_score_timeline(video: Path):
    """Sample the video at 1 fps and return [(timestamp, scene_score), ...].

    scene_score measures how different each sampled frame is from the
    previous one (0 = identical, 1 = totally different). Downscaling keeps
    this pass fast even on long videos.
    """
    with tempfile.NamedTemporaryFile(
            mode="r", suffix=".txt", delete=False) as meta:
        meta_path = Path(meta.name)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(video), "-an",
        "-vf", (f"fps=1,scale=320:-2,select='gte(scene,0)',"
                f"metadata=print:file={meta_path}"),
        "-f", "null", "-",
    ]
    subprocess.run(cmd, check=True)
    text = meta_path.read_text(encoding="utf-8", errors="ignore")
    meta_path.unlink(missing_ok=True)

    scores = []
    pending_t = None
    for line in text.splitlines():
        m = re.search(r"pts_time:([0-9.]+)", line)
        if m:
            pending_t = float(m.group(1))
            continue
        m = re.search(r"lavfi\.scene_score=([0-9.]+)", line)
        if m and pending_t is not None:
            scores.append((pending_t, float(m.group(1))))
            pending_t = None
    return scores


def _adaptive_threshold(scores):
    """Pick a scene threshold from the video's own score distribution.

    Uses median + 8*MAD (median absolute deviation) of the per-second change
    scores. Unlike mean/stddev, this baseline ignores the slide-change spikes
    themselves, so steady noise (webcam corner, cursor motion, handwriting)
    sets the floor and genuine slide changes rise above it.
    """
    if not scores:
        return 0.3
    vals = sorted(s for _, s in scores)
    n = len(vals)
    median = vals[n // 2]
    mad = sorted(abs(v - median) for v in vals)[n // 2]
    thr = median + 8 * mad
    return max(0.04, min(thr, 0.5))


def extract_scene_frames(video: Path, frames_dir: Path,
                         threshold: float, interval: float = 0.0):
    """Extract screenshots from a video.

    If `interval` > 0, grab one frame every `interval` seconds. Otherwise use
    ffmpeg scene-change detection (good for slide decks). Always includes a
    frame near the start. Returns a sorted list of (timestamp, image_path).
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Clear any stale frames from a previous run.
    for old in frames_dir.glob("frame_*.jpg"):
        old.unlink()

    if interval and interval > 0:
        # Fixed cadence: timestamps are deterministic (i * interval), and the
        # fps filter carries no metadata to parse, so compute them directly.
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video),
            "-vf", f"fps=1/{interval},format=yuvj420p",
            "-strict", "unofficial",
            "-vsync", "vfr", "-q:v", "3",
            str(frames_dir / "frame_%04d.jpg"),
        ]
        subprocess.run(cmd, check=True)
        images = sorted(frames_dir.glob("frame_*.jpg"))
        timestamps = [i * interval for i in range(len(images))]
        scenes = list(zip(timestamps, images))
    else:
        # Adaptive scene detection in two passes.
        #
        # Pass 1: sample the video at 1 fps and record EVERY frame's
        # scene-change score (how different it is from the previous sample).
        # A fixed threshold like 0.3 only catches hard cuts; slide lectures
        # with scrolling/handwriting produce much smaller scores, so instead
        # we pick a threshold from the video's own score distribution.
        scores = _scene_score_timeline(video)

        if threshold and threshold > 0:
            thr = threshold  # user explicitly chose a sensitivity
        else:
            thr = _adaptive_threshold(scores)

        # Choose capture times: score above threshold, with a minimum gap so
        # one slide transition doesn't yield several near-identical frames.
        min_gap = 2.0
        times, last = [], -min_gap
        for t, s in scores:
            if s >= thr and t - last >= min_gap:
                times.append(t)
                last = t
        # Safety cap to avoid absurd frame counts on noisy videos.
        max_frames = 300
        if len(times) > max_frames:
            ranked = sorted(scores, key=lambda x: -x[1])[:max_frames]
            times = sorted(t for t, _ in ranked)

        # Pass 2: extract one exact frame at each chosen timestamp.
        scenes = []
        for i, t in enumerate(times, start=1):
            img = frames_dir / f"frame_{i:04d}.jpg"
            rc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                 "-vf", "format=yuvj420p", "-strict", "unofficial",
                 "-q:v", "3", str(img)],
            ).returncode
            if rc == 0 and img.exists():
                scenes.append((t, img))

    # Ensure there's an opening frame at/near 0 for the intro.
    if not scenes or scenes[0][0] > 1.0:
        intro = frames_dir / "frame_0000.jpg"
        rc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-ss", "0", "-i", str(video), "-frames:v", "1",
             "-vf", "format=yuvj420p", "-strict", "unofficial",
             "-q:v", "3", str(intro)],
        ).returncode
        if rc == 0 and intro.exists():
            scenes.insert(0, (0.0, intro))

    return scenes


def write_notes_markdown(video: Path, segments, scenes, notes_path: Path,
                         frames_dir: Path):
    """Build a Markdown notes file interleaving slide images with transcript.

    For each captured frame, the text spoken from that frame's timestamp until
    the next frame's timestamp is grouped beneath it. Written atomically.
    """
    import os
    from urllib.parse import quote
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    # Image links relative to the notes file's own directory. URL-encode so
    # spaces and special characters in folder names don't break Markdown.
    rel_dir = quote(os.path.relpath(frames_dir, notes_path.parent))
    tmp_path = notes_path.with_suffix(notes_path.suffix + ".part")

    # Boundaries between scenes; last scene runs to the end.
    boundaries = [ts for ts, _ in scenes]

    def text_between(start_t, end_t):
        parts = [t for (s, e, t) in segments
                 if t and start_t <= s < end_t]
        return " ".join(parts).strip()

    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(f"# {video.stem} — Lecture Notes\n\n")
        f.write(f"*Source video: `{video.name}`*\n\n")

        if not scenes:
            # No frames captured: fall back to plain transcript text.
            f.write(" ".join(t for (_, _, t) in segments if t) + "\n")
        else:
            for idx, (ts, img) in enumerate(scenes):
                next_ts = boundaries[idx + 1] if idx + 1 < len(boundaries) \
                    else float("inf")
                f.write(f"## {format_clock(ts)}\n\n")
                f.write(f"![slide at {format_clock(ts)}]"
                        f"({rel_dir}/{img.name})\n\n")
                body = text_between(ts, next_ts)
                if body:
                    f.write(body + "\n\n")

    os.replace(tmp_path, notes_path)
    return notes_path


def _print_progress(current: float, total: float, segments: int) -> None:
    """Render an in-place progress bar to stderr."""
    if total > 0:
        frac = min(current / total, 1.0)
        filled = int(frac * 30)
        bar = "#" * filled + "-" * (30 - filled)
        msg = (f"    [{bar}] {frac * 100:5.1f}%  "
               f"{format_timestamp(current)} / {format_timestamp(total)}")
    else:
        # Unknown duration: just show elapsed audio position and segment count.
        msg = f"    {format_timestamp(current)} processed ({segments} segments)"
    print("\r" + msg, end="", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe all videos in a folder to .txt and .srt.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("source", help="Source folder containing video files.")
    parser.add_argument(
        "-o", "--output",
        help="Base output folder (default: each video's own folder). Outputs "
             "are sorted into transcripts/, subtitles/, notes/ subfolders.",
    )
    parser.add_argument(
        "--model", default="small",
        help="Whisper model size: tiny, base, small, medium, large-v3 "
             "(default: small).",
    )
    parser.add_argument(
        "--lang", default=None,
        help="Language code (e.g. en, es, hi). Default: auto-detect.",
    )
    parser.add_argument(
        "--recursive", action="store_true",
        help="Search subfolders recursively.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-transcribe even if transcript files already exist.",
    )
    parser.add_argument(
        "--device", default="auto",
        help="Compute device: auto, cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--no-notes", action="store_true",
        help="Skip the Markdown lecture notes with screenshots (notes are on "
             "by default).",
    )
    parser.add_argument(
        "--scene-threshold", type=float, default=0.0,
        help="Scene-change sensitivity for screenshots, 0-1. Default: "
             "adaptive (picked from each video's own change profile). "
             "Lower = more frames.",
    )
    parser.add_argument(
        "--interval", type=float, default=0.0,
        help="Capture a screenshot every N seconds instead of on scene "
             "change (e.g. --interval 30).",
    )
    args = parser.parse_args()

    source = Path(args.source).expanduser().resolve()
    if not source.is_dir():
        print(f"ERROR: source folder not found: {source}", file=sys.stderr)
        return 1

    # By default, write each transcript next to its video. If -o is given,
    # all transcripts go into that single folder instead.
    output = Path(args.output).expanduser().resolve() if args.output else None
    if output:
        output.mkdir(parents=True, exist_ok=True)

    # Dependency checks
    if shutil.which("ffmpeg") is None:
        print("ERROR: ffmpeg not found on PATH. Install it first "
              "(e.g. 'brew install ffmpeg' or 'sudo apt install ffmpeg').",
              file=sys.stderr)
        return 1
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("ERROR: faster-whisper not installed. Run:\n"
              "    pip install faster-whisper", file=sys.stderr)
        return 1

    videos = find_videos(source, args.recursive)
    if not videos:
        print(f"No video files found in {source}"
              f"{' (recursive)' if args.recursive else ''}.")
        return 0

    print(f"Found {len(videos)} video(s). Loading model '{args.model}'...")
    device = args.device
    compute_type = "int8" if device in ("cpu", "auto") else "float16"
    try:
        model = WhisperModel(args.model, device=device,
                             compute_type=compute_type)
    except Exception:
        # Fallback to safe CPU settings
        model = WhisperModel(args.model, device="cpu", compute_type="int8")

    failures = 0
    for idx, video in enumerate(videos, start=1):
        # Base directory for this video's outputs: the -o folder if given,
        # otherwise the video's own folder. Files are sorted into subfolders.
        base = output if output else video.parent
        txt_path = base / "transcripts" / f"{video.stem}.txt"
        srt_path = base / "subtitles" / f"{video.stem}.srt"
        notes_path = base / "notes" / f"{video.stem}.notes.md"
        frames_dir = base / "notes" / f"{video.stem}_frames"

        # Resume safely: only skip when EVERY expected output already exists.
        # Atomic writes guarantee a present file is a complete file.
        done = txt_path.exists() and srt_path.exists() and (
            args.no_notes or notes_path.exists())
        if not args.overwrite and done:
            print(f"[{idx}/{len(videos)}] Skipping (done): {video.name}")
            continue

        print(f"[{idx}/{len(videos)}] Transcribing: {video.name} ...")
        try:
            segments, info = model.transcribe(
                str(video),
                language=args.lang,
                vad_filter=True,
            )
            total_duration = getattr(info, "duration", 0.0) or 0.0
            txt_path, srt_path, seg_list = write_outputs(
                segments, txt_path, srt_path, total_duration
            )
            detected = getattr(info, "language", None)
            lang_note = f" [lang={detected}]" if detected else ""
            print(f"    -> transcripts/{txt_path.name}, "
                  f"subtitles/{srt_path.name}{lang_note}")

            if not args.no_notes:
                print("    capturing screenshots...", flush=True)
                try:
                    scenes = extract_scene_frames(
                        video, frames_dir,
                        args.scene_threshold, args.interval,
                    )
                    write_notes_markdown(
                        video, seg_list, scenes, notes_path, frames_dir
                    )
                    print(f"    -> notes/{notes_path.name} "
                          f"({len(scenes)} screenshots)")
                except Exception as e:
                    print(f"    !! Notes generation failed: {e}",
                          file=sys.stderr)
        except Exception as e:
            failures += 1
            print(f"    !! Failed: {e}", file=sys.stderr)

    dest = str(output) if output else "alongside each video"
    print(f"\nDone. Output ({dest}) is sorted into "
          f"transcripts/, subtitles/, and notes/ subfolders.")
    if failures:
        print(f"{failures} file(s) failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
