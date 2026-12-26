"""
Video Recognition tool — call qwen3-omni-flash to watch video.

Input: video_path + text_prompt + optional image_ref
Output: dict {caption, tags, suggested_dims, raw_omni_text}

Video and image inline via base64 data URI (simple, portable; can switch to OSS URL later).

CLI: python -m Agent.tools.video_recognition --video <path> --prompt "<text>"
     Run recognition on a single video sample and print JSON output.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

from Agent.core.llm_client import (
    AGENT_ROOT,
    CONFIG,
    get_client,
    render_dim_catalog_for_prompt,
)


PROMPT_TEMPLATE_PATH = AGENT_ROOT / "core" / "prompts" / "recognition.txt"


def _data_uri(path: str | Path, mime_prefix: str) -> str:
    """Encode local file as data:<mime>;base64,... form"""
    p = Path(path)
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    ext = p.suffix.lstrip(".").lower()
    return f"data:{mime_prefix}/{ext};base64,{b64}"


def _build_system_prompt() -> str:
    template = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8")
    return template.replace("{dim_catalog}", render_dim_catalog_for_prompt())


def _parse_json_loose(raw: str) -> dict | None:
    """Fault-tolerant JSON parsing. If model added ```json fences or extraneous text, try to recover."""
    s = raw.strip()
    # Strip markdown fences
    if s.startswith("```"):
        s = s.strip("`")
        # Might be ```json\n...\n```
        if s.lstrip().lower().startswith("json"):
            s = s.lstrip()[4:]
    # Find from first { to last }
    l = s.find("{")
    r = s.rfind("}")
    if l == -1 or r == -1 or r < l:
        return None
    candidate = s[l:r + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


_IMAGE_CAPTION_INSTRUCTION = (
    "You are looking at a reference image used as the conditioning input for an "
    "image-to-video generation task. Describe the image in one concise paragraph "
    "(3-5 sentences). Cover: subject, scene, key visual attributes (colour, "
    "lighting, composition, style), and anything notable that the generated "
    "video would be expected to preserve (identity, clothes, background). "
    "Respond with the description only — no JSON, no markdown."
)


async def _describe_image(image_path: str) -> str:
    """Let omni watch a single image independently, get a natural language caption."""
    client = get_client()
    resp = await client.chat.completions.create(
        model=CONFIG["qwen_omni_model"],
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": _data_uri(image_path, "image")}},
                {"type": "text", "text": _IMAGE_CAPTION_INSTRUCTION},
            ],
        }],
    )
    return (resp.choices[0].message.content or "").strip()


async def video_recognition(
    video_path: str,
    text_prompt: str,
    image_ref: str | None = None,
) -> dict:
    """
    Returns: {
        "caption": str,
        "tags": dict,
        "suggested_dims": list[str],
        "raw_omni_text": str,         # model raw text, for reference
        "image_caption": str | None,  # image-to-video only (from _describe_image)
        "parse_ok": bool,
        "elapsed_sec": float,
    }
    Note:
        qwen-omni doesn't accept video+image mix in same message, so for image-to-video
        split into two steps: first look at image independently to get caption, then send only video with image caption
        spliced into text to tell model.
    """
    client = get_client()
    system = _build_system_prompt()

    t0 = time.monotonic()

    # Image-to-video: first describe image, then take video path
    image_caption: str | None = None
    if image_ref:
        image_caption = await _describe_image(image_ref)

    # Video call: only send video, image info via text description
    user_content: list[dict] = [
        {"type": "video_url",
         "video_url": {"url": _data_uri(video_path, "video")}},
    ]
    text_block = f"Generation prompt used to produce this video:\n\n{text_prompt}"
    if image_caption:
        text_block += (
            "\n\nThis is an image-to-video task. The reference image was "
            f"described as:\n{image_caption}"
        )
    user_content.append({"type": "text", "text": text_block})

    resp = await client.chat.completions.create(
        model=CONFIG["qwen_omni_model"],
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    )
    elapsed = time.monotonic() - t0

    raw = resp.choices[0].message.content or ""
    parsed = _parse_json_loose(raw)
    if parsed is None:
        return {
            "caption": "",
            "tags": {},
            "suggested_dims": [],
            "raw_omni_text": raw,
            "image_caption": image_caption,
            "parse_ok": False,
            "elapsed_sec": elapsed,
        }
    return {
        "caption": parsed.get("caption", ""),
        "tags": parsed.get("tags", {}),
        "suggested_dims": parsed.get("suggested_dims", []),
        "raw_omni_text": raw,
        "image_caption": image_caption,
        "parse_ok": True,
        "elapsed_sec": elapsed,
    }


# ============================================================
# CLI smoke test — directly run recognition on single (video, prompt[, image])
# ============================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Video recognition smoke test")
    ap.add_argument("--video", required=True, help="video path")
    ap.add_argument("--prompt", required=True, help="generation prompt")
    ap.add_argument("--image", default=None, help="(optional) image-to-video reference image path")
    args = ap.parse_args()

    out = asyncio.run(video_recognition(
        video_path=args.video, text_prompt=args.prompt, image_ref=args.image))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
