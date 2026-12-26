import csv
import json
import os
import time
from openai import OpenAI


from pathlib import Path
_script_dir = Path(__file__).resolve().parent
_have_root = _script_dir.parents[1]
CSV_PATH = str(_have_root / "Prompt" / "id_prompt.csv")
OUTPUT_PATH = str(_script_dir / "text_video.json")

client = OpenAI(
    api_key=os.getenv("HAVE_LLM_API_KEY", ""),
    base_url=os.getenv("HAVE_LLM_BASE_URL", ""),
)

SYSTEM_PROMPT = """You are a visual content extractor. From a video script snippet, extract ONLY the visual description and remove all audio-related content.

Rules:
1. KEEP all visual content: character appearance, actions, expressions, objects, scenery, camera movement (e.g. "wide shot", "tracking camera", "close-up"), lighting descriptions.
2. REMOVE all audio content: anything after "Audio:", including quoted speech and parenthesized sound effects.
3. REMOVE all narration content: anything after "Narration:".
4. REMOVE all dialogue content: "(Dialogue) ... speaks: ..." or "(Dialogue) ...: ...".
5. REMOVE time tags like [0-5s], [5-10s].
6. REMOVE scene/style tags like [Studio Lighting], [Cyberpunk Anime style].
7. REMOVE "Shot N:" labels.
8. DO NOT rephrase or rewrite the visual parts — keep the original wording exactly.
9. If there is no visual content, return exactly an empty string.

Examples:
- Input: [Studio Lighting] [0-5s] Shot 1: A professional female news anchor stands confidently in front of a digital weather map. Audio: "Welcome back to the evening news. A major storm is approaching."
  Output: A professional female news anchor stands confidently in front of a digital weather map.

- Input: Shot 2: Medium shot, fixed camera. The girl performs a flawless backflip while the boy cheers in the background. (Dialogue) Girl speaks: "Easy!" Landing thud sound effect.
  Output: Medium shot, fixed camera. The girl performs a flawless backflip while the boy cheers in the background.

- Input: Shot 1: A cute kitten looks up and meows softly. Audio: "(Soft meow)"
  Output: A cute kitten looks up and meows softly.

- Input: Shot 2: Close-up on hands. The pirate unrolls a yellowed map that has "LOST" written in red at the top. Audio: (Paper rustling). (Dialogue) Pirate: "The legend is real!"
  Output: Close-up on hands. The pirate unrolls a yellowed map that has "LOST" written in red at the top.

IMPORTANT: Return ONLY the extracted visual text. No explanations, no labels, no quotes around the result."""


def extract_visual(shot_text):
    if not shot_text.strip():
        return ""
    try:
        response = client.chat.completions.create(
            model=os.getenv("HAVE_LLM_MODEL", "gemini-2.5-pro"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": shot_text},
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
                    {"role": "user", "content": shot_text},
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

        shot2_start = text_10s.find("Shot 2:")
        if shot2_start == -1:
            shot_1_text = text_10s
            shot_2_text = ""
        else:
            shot_1_text = text_10s[:shot2_start]
            shot_2_text = text_10s[shot2_start:]

        print(f"[{i+1}/{len(rows)}] id={vid} extracting...")

        shot_1_final = extract_visual(shot_1_text)
        shot_2_final = extract_visual(shot_2_text)

        print(f"  shot_1: {shot_1_final}")
        print(f"  shot_2: {shot_2_final}")

        results[vid] = [shot_1_final, shot_2_final]

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone. {len(results)} entries saved to {OUTPUT_PATH}")

    bad_keywords = ["Audio:", "Narration:", "(Dialogue)"]
    violations = []
    for vid, shots in results.items():
        for idx, s in enumerate(shots):
            for kw in bad_keywords:
                if kw in s:
                    violations.append(f"ID {vid} Shot {idx+1}: contains '{kw}'")
    if violations:
        print(f"\nViolations ({len(violations)}):")
        for v in violations:
            print(f"  {v}")
    else:
        print("\nValidation passed: no audio/dialogue keywords found in output.")


if __name__ == "__main__":
    main()
