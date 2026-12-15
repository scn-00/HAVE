#!/usr/bin/env python3
"""Generate Agent/inputs.jsonl from id_prompt.csv + video files.

Usage:
    cd code/
    python -m Agent.dataset.get_inputjsonl --model kling_3_0
    python -m Agent.dataset.get_inputjsonl --model kling_3_0 --output Agent/inputs.jsonl

Logic:
    1. Read HAVE/Prompt/id_prompt.csv → {id: {"8s": prompt, "10s": prompt}}
    2. Scan videos/ for {id}.{model}.mp4
    3. ffprobe each video to get actual duration
    4. Pick 8s or 10s prompt based on duration (< 9s → 8s, else 10s)
    5. Check if HAVE/Images/{id}.png exists → add as image_ref
    6. Output JSONL, with paths written relative to code/ (the directory the
       Agent CLI is invoked from)
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


# ── paths relative to code/ (project root) ──────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # code/
DEFAULT_PROMPT_CSV = PROJECT_ROOT / "HAVE" / "Prompt" / "id_prompt.csv"
DEFAULT_VIDEO_DIR = PROJECT_ROOT / "videos"
DEFAULT_IMAGE_DIR = PROJECT_ROOT / "HAVE" / "Images"
DEFAULT_OUTPUT = PROJECT_ROOT / "Agent" / "inputs.jsonl"


def get_video_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {video_path}\n{p.stderr}")
    return float(p.stdout.strip())


def load_id_prompt(path: Path) -> dict[str, dict[str, str]]:
    """id_prompt.csv → {id: {"8s": prompt, "10s": prompt}}"""
    result: dict[str, dict[str, str]] = {}
    with open(path, encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 3:
                continue
            vid = row[0].strip()
            result[vid] = {"8s": row[1].strip(), "10s": row[2].strip()}
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Agent/inputs.jsonl")
    ap.add_argument("--model", required=True,
                    help="Model name (e.g. kling_3_0) — matches video filenames {id}.{model}.mp4")
    ap.add_argument("--prompt-csv", default=str(DEFAULT_PROMPT_CSV),
                    help=f"id_prompt.csv path (default: {DEFAULT_PROMPT_CSV})")
    ap.add_argument("--video-dir", default=str(DEFAULT_VIDEO_DIR),
                    help=f"Video directory (default: {DEFAULT_VIDEO_DIR})")
    ap.add_argument("--image-dir", default=str(DEFAULT_IMAGE_DIR),
                    help=f"Image directory for reference images (default: {DEFAULT_IMAGE_DIR})")
    ap.add_argument("--image-suffix", default=".png",
                    help="Image file suffix (default: .png)")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT),
                    help=f"Output JSONL path (default: {DEFAULT_OUTPUT})")
    ap.add_argument("--video-prefix", default="videos/",
                    help="Prefix for video paths in JSONL, relative to code/ (default: videos/)")
    ap.add_argument("--image-prefix", default="HAVE/Images/",
                    help="Prefix for image paths in JSONL, relative to code/ (default: HAVE/Images/)")
    args = ap.parse_args()

    model = args.model
    video_dir = Path(args.video_dir)
    image_dir = Path(args.image_dir)
    output_path = Path(args.output)
    prompt_csv = Path(args.prompt_csv)

    # 1. Load prompts
    if not prompt_csv.exists():
        print(f"[ERROR] prompt CSV not found: {prompt_csv}", file=sys.stderr)
        sys.exit(1)
    id_prompt = load_id_prompt(prompt_csv)

    # 2. Scan videos
    pattern = f"*.{model}.mp4"
    video_files = sorted(video_dir.glob(pattern))
    if not video_files:
        print(f"[ERROR] No videos matching '{pattern}' in {video_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(video_files)} videos for model '{model}'")

    # 3. Build JSONL entries
    lines: list[str] = []
    skipped: list[str] = []
    for vpath in video_files:
        # Extract ID from filename: "13.kling_3_0.mp4" → "13"
        vid = vpath.stem.split(".")[0]  # stem = "13.kling_3_0" → ["13", "kling_3_0"]

        if vid not in id_prompt:
            skipped.append(f"{vpath.name} (id {vid} not in id_prompt.csv)")
            continue

        # 3a. Detect duration
        try:
            duration = get_video_duration(vpath)
        except Exception as e:
            skipped.append(f"{vpath.name} (ffprobe error: {e})")
            continue

        dur_type = "8s" if duration < 9.0 else "10s"
        prompt = id_prompt[vid][dur_type]

        # 3b. Check image
        image_path = image_dir / f"{vid}{args.image_suffix}"
        image_entry = f"{args.image_prefix}{vid}{args.image_suffix}" if image_path.exists() else None

        entry = {
            "prompt": prompt,
            "video": f"{args.video_prefix}{vpath.name}",
        }
        if image_entry:
            entry["image"] = image_entry

        lines.append(json.dumps(entry, ensure_ascii=False))

    # 4. Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {len(lines)} entries to {output_path}")
    if skipped:
        print(f"Skipped {len(skipped)} videos:")
        for s in skipped:
            print(f"  - {s}")


if __name__ == "__main__":
    main()
