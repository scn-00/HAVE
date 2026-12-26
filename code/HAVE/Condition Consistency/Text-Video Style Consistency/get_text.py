import csv
import json
import os
import time
from openai import OpenAI


from pathlib import Path
_script_dir = Path(__file__).resolve().parent
_have_root = _script_dir.parents[1]
CSV_PATH = str(_have_root / "Prompt" / "id_prompt.csv")
OUTPUT_PATH = str(_script_dir / "text_video_style.json")

client = OpenAI(
    api_key=os.getenv("HAVE_LLM_API_KEY", ""),
    base_url=os.getenv("HAVE_LLM_BASE_URL", ""),
)

SYSTEM_PROMPT = """You are a visual-style extractor. From a video script snippet, extract ONLY the overall visual STYLE of the video and discard everything else.

Background:
- Each script begins with a style tag in square brackets, e.g. [Watercolor painting style], [16-bit Pixel Art Style], [Cyberpunk Anime style].
- This tag describes the artistic/visual rendering style of the whole video. That is the only thing you must return.

Rules:
1. RETURN the visual style as a concise natural-language phrase suitable for a CLIP text encoder (e.g. "Watercolor painting style", "16-bit pixel art style", "Cyberpunk anime style").
2. Keep the wording of the style tag; only strip the surrounding square brackets and normalize casing if needed.
3. REMOVE everything that is not style: time tags ([0-5s]), "Shot N:" labels, scene content, character actions, camera movement, lighting, objects, audio/narration/dialogue.
4. DO NOT invent a style. If the snippet contains no style tag, return exactly an empty string.

Examples:
- Input: [Watercolor painting style] [0-6s] Shot 1: Soft lighting, wide shot. A graceful dancer performs an aerial spin. Narration: "Even in the darkest times, we dance."
  Output: Watercolor painting style

- Input: [16-bit Pixel Art Style] [0-6s] Shot 1: Dungeon torchlight. A hooded wizard waves a staff. (Dialogue) Wizard speaks: "Morphos!"
  Output: 16-bit pixel art style

- Input: [AAA Game Engine Style (Unreal Engine 5)] [0-6s] Shot 1: Neon-lit city, two soldiers clash energy swords.
  Output: AAA game engine style (Unreal Engine 5)

IMPORTANT: Return ONLY the extracted style phrase. No explanations, no labels, no quotes around the result."""


def extract_style(prompt_text):
    if not prompt_text.strip():
        return ""
    try:
        response = client.chat.completions.create(
            model=os.getenv("HAVE_LLM_MODEL", "gemini-2.5-pro"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
            temperature=0,
        )
        result = response.choices[0].message.content.strip()
        if result in ('""', "''", "empty string", "None", "none", ""):
            return ""
        return result.strip('"').strip("'")
    except Exception as e:
        print(f"  API error: {e}, retrying in 3s...")
        time.sleep(3)
        try:
            response = client.chat.completions.create(
                model=os.getenv("HAVE_LLM_MODEL", "gemini-2.5-pro"),
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                ],
                temperature=0,
            )
            result = response.choices[0].message.content.strip()
            if result in ('""', "''", "empty string", "None", "none", ""):
                return ""
            return result.strip('"').strip("'")
        except Exception as e2:
            print(f"  Retry failed: {e2}")
            return ""


def main():
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)
        rows = list(reader)

    print(f"Total rows: {len(rows)}")
    results = {}

    for i, row in enumerate(rows):
        vid = row[0].strip()
        text_10s = row[2].strip()

        print(f"[{i+1}/{len(rows)}] id={vid} extracting...")

        style = extract_style(text_10s)
        print(f"  style: {style}")

        results[vid] = style

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone. {len(results)} entries saved to {OUTPUT_PATH}")

    empties = [vid for vid, s in results.items() if not s]
    if empties:
        print(f"\nEmpty styles ({len(empties)}): {empties}")
    else:
        print("\nValidation passed: every id has a non-empty style.")


if __name__ == "__main__":
    main()
