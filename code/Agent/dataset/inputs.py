"""
Product input loading — construct Sample from (text_prompt, video_path[, image_ref]) directly.

Input sources (one of three):
  1. Direct list[dict]: [{"prompt":..., "video":..., "image":...}, ...]
  2. JSONL file: each line is one dict as above
  3. CLI single: --video --prompt [--image]

Each Sample has a stable string id (used for staging directory / report).
Defaults to video filename stem; can be overridden by explicit id.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Sample:
    id: str                      # stable identifier (default video stem)
    prompt: str                  # generation prompt (pure natural language)
    video_path: str              # video absolute path
    image_ref: str | None = None # reference image for image-to-video (optional)
    # backward compatibility: dimension_selection / video_recognition use .type / .prompt_id
    type: str = "text_to_video"

    @property
    def prompt_id(self) -> str:  # old code occasionally references this, maintain compatibility
        return self.id


def _make_sample(prompt: str, video: str, image: str | None = None,
                 sid: str | None = None) -> Sample:
    vp = Path(video)
    if not vp.exists():
        raise FileNotFoundError(f"video not found: {video}")
    if image is not None and not Path(image).exists():
        raise FileNotFoundError(f"image_ref not found: {image}")
    sid = sid or vp.stem
    return Sample(
        id=sid,
        prompt=prompt.strip(),
        video_path=str(vp.resolve()),
        image_ref=str(Path(image).resolve()) if image else None,
        type="image_to_video" if image else "text_to_video",
    )


def load_samples(items: list[dict]) -> list[Sample]:
    """Construct list of Sample from list[dict].

    Each dict accepts keys: prompt (required), video (required), image (optional), id (optional).
    """
    samples: list[Sample] = []
    seen: set[str] = set()
    for i, it in enumerate(items):
        if "prompt" not in it or "video" not in it:
            raise ValueError(f"item[{i}] missing prompt or video: {it}")
        s = _make_sample(it["prompt"], it["video"], it.get("image"), it.get("id"))
        if s.id in seen:
            raise ValueError(f"duplicate sample id: {s.id} (specify explicit id to differentiate)")
        seen.add(s.id)
        samples.append(s)
    return samples


def load_samples_jsonl(path: str | Path) -> list[Sample]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return load_samples(items)


def sample_to_dict(s: Sample) -> dict:
    return asdict(s)


# ============================================================
# CLI: validate that inputs can be loaded
# ============================================================

def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Load and validate product inputs")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--jsonl", help="JSONL file, each line {prompt, video, image?}")
    g.add_argument("--video", help="Single: video path")
    ap.add_argument("--prompt", help="Single: generation prompt (pair with --video)")
    ap.add_argument("--image", default=None, help="Single: reference image (optional)")
    args = ap.parse_args()

    if args.jsonl:
        samples = load_samples_jsonl(args.jsonl)
    else:
        if not args.prompt:
            ap.error("--video requires --prompt")
        samples = load_samples([{"prompt": args.prompt, "video": args.video,
                                 "image": args.image}])

    print(f"Loaded {len(samples)} samples:")
    for s in samples:
        print(json.dumps(sample_to_dict(s), ensure_ascii=False))


if __name__ == "__main__":
    main()
