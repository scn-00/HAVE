# get_text.py
# From the "10s version" column of id_prompt.csv, segment by Shot 1 / Shot 2,
# call LLM to extract and format audio content for each segment (keep dialogue as-is,
# rewrite sound effects as "This is a sound of ..."), output as JSON list of {id, shot_1, shot_2}.

import csv
import json
import os
import time
from openai import OpenAI

from pathlib import Path
_script_dir = Path(__file__).resolve().parent
_have_root = _script_dir.parents[1]
CSV_PATH = str(_have_root / "Prompt" / "id_prompt.csv")
OUTPUT_PATH = str(_script_dir / "text_audio.json")

client = OpenAI(
    api_key=os.getenv("HAVE_LLM_API_KEY", ""),
    base_url=os.getenv("HAVE_LLM_BASE_URL", ""),
)

SYSTEM_PROMPT = """You are an audio content extractor. From a video script snippet, extract the audio/narration/dialogue content and format it according to these rules:

1. Pure speech (a person speaking) → keep the original text as-is.
2. Pure sound effect or BGM (in parentheses like "(Loud roar)" or "(Winter holiday BGM)") → rewrite as a grammatically correct English sentence starting with "This is a sound of ...".
3. Mixed (speech + sound effect) → keep the speech part as-is, rewrite the sound effect part as "This is a sound of ...", then combine them into one fluent sentence.
4. If there is no audio content → return exactly an empty string.

Examples:
- Input: Audio: "Welcome back to the evening news."
  Output: Welcome back to the evening news.
- Input: Audio: "(Loud motorcycle engine revving)"
  Output: This is a sound of a loud motorcycle engine revving.
- Input: Audio: "(Fast, complex classical piano playing)" "The music took control of his very soul."
  Output: This is a sound of fast, complex classical piano playing. The music took control of his very soul.
- Input: Audio: "I wish for happiness for all of us. (Blowing sound)"
  Output: I wish for happiness for all of us. This is a sound of someone blowing.
- Input: Audio: "(Winter holiday BGM)"
  Output: This is a sound of winter holiday background music.
- Input: Audio: "(Piano music builds to a dramatic crescendo)"
  Output: This is a sound of piano music building to a dramatic crescendo.

IMPORTANT: Return ONLY the formatted text. No explanations, no labels, no quotes around the result."""


def extract_and_format(shot_text):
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
        if result in ('""', "''", "empty string", "none", "None", "empty string"):
            return ""
        result = result.strip('"').strip("'")
        return result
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
            if result in ('""', "''", "empty string", "none", "None", "empty string"):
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
    results = []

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

        shot_1_final = extract_and_format(shot_1_text)
        shot_2_final = extract_and_format(shot_2_text)

        print(f"  shot_1: {shot_1_final}")
        print(f"  shot_2: {shot_2_final}")

        results.append({
            "id": vid,
            "shot_1": shot_1_final,
            "shot_2": shot_2_final,
        })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone. {len(results)} entries saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
