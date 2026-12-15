# calc_text_audio_consistency.py
# ---------------------------------------------------------------------
# Core Processing Logic (Text-Audio Consistency):
# Evaluates the semantic consistency between "actual audio content" in generated videos
# and "audio content described in the script". That is: whether the dialogue/sound effects/BGM
# required by the script actually appear in the generated video's audio track.
#
# 1. Text Preparation (prerequisite step, completed by get_text.py):
#    Extract audio descriptions from video generation script (id_prompt.csv) for each video,
#    segmented by Shot 1 / Shot 2, and uniformly formatted via LLM:
#    - Pure dialogue (Speech): Keep original text, e.g. "Welcome back to the evening news."
#    - Pure sound effect/BGM: Rewrite as natural language description "This is a sound of ...",
#      aligning with CLAP training caption distribution, improving distinguishability in feature space.
#    - Mixed type (dialogue + sound effect): Keep dialogue part, rewrite sound effect part then concatenate,
#      ensuring grammatical coherence.
#    Output as text_audio.json: [{"id": "1", "shot_1": "...", "shot_2": "..."}, ...]
#
# 2. Audio Feature Extraction and Similarity Calculation (sliding window mechanism):
#    Use CLAP (Contrastive Language-Audio Pretraining) model to calculate cosine similarity
#    between text descriptions and actual audio in shared embedding space.
#    - Sliding window segmentation:
#      * Segment complete video audio (mono, 48kHz) by sliding window.
#      * Default window size 5s, stride 2.5s (50% overlap).
#      * Design rationale: In generated video audio, target content (dialogue/sound effects)
#        may not span the entire duration, but concentrate in certain seconds. Sliding window
#        scanning ensures no time period is missed.
#    - Per-window calculation:
#      * Extract CLAP Audio Embedding for each window, calculate cosine similarity with Text Embedding.
#      * No silence filtering—if script describes dialogue but actual audio is silent, low score is
#        the correct evaluation result and should not be skipped. This differs from silence tolerance
#        in Multi-Shot Consistency: there, silence filtering avoids background noise interfering with
#        "inter-audio similarity"; here, silence itself is a signal of "text-audio inconsistency".
#    - Top-K aggregation:
#      * Take top-k (default k=1) from all window similarities and average, as the shot's score.
#      * Design rationale: Target audio content usually covers only partial time windows, taking top-k
#        rather than global average focuses on "best matching segment", avoiding dilution by irrelevant
#        windows (such as silent intervals, background noise).
#
# 3. Video-level aggregation:
#    - Average scores of Shot 1 and Shot 2 with equal weight: score = 0.5 * score_1 + 0.5 * score_2
#    - Missing handling:
#      * If a shot's text is empty (no audio description for that segment in script), that shot
#        doesn't participate in calculation, final score = the other shot's score.
#      * If both shots' text is empty, the video has no score (marked as empty).
#
# 4. Value range:
#    - Raw cosine similarity range [-1, 1], normalized to [0, 1] via (score + 1) / 2.
#    - 0.5 corresponds to cosine similarity 0 (orthogonal/unrelated), closer to 1 indicates better match.
# ---------------------------------------------------------------------
# Code Description:
#
# Input:
#   - --txt_dir: Video path list directory, each .txt file contains one video absolute path per line
#     (consistent with calc_multi_shot_consistency.py data loading approach)
#   - --text_audio_json: Text data file (default text_audio.json, relative path)
#
# Processing flow:
#   Load CLAP model (once) -> iterate txt files -> process videos one by one ->
#   shot_1/shot_2 each sliding window + topk aggregation -> equal weight average -> output scores
#
# Output:
#   - Under Score/ directory, generate score_{name}.txt per txt filename
#     Format: video, score, video_path
#     Append average score of all videos at the end.
#   - No intermediate result files written, all intermediate data processed in memory.
#
# Environment dependencies:
#   - pip install numpy torch laion_clap
#   - System needs ffmpeg installed
#
# Key parameter defaults:
#   - audio_sr: 48000 (sampling rate)
#   - window_sec: 5.0 (sliding window size)
#   - hop_sec: 2.5 (stride, 50% overlap)
#   - topk: 1 (take highest similarity window)
# ---------------------------------------------------------------------

import os
import json
import subprocess
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import laion_clap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from download_load_model import load_laion_clap_from_dir

SCRIPT_DIR = Path(__file__).resolve().parent
TEXT_AUDIO_JSON = SCRIPT_DIR / "text_audio.json"


# ============================================================
# Utils
# ============================================================
def _l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps))


def int16_to_float32(x: np.ndarray) -> np.ndarray:
    return (x / 32767.0).astype(np.float32)


def float32_to_int16(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, a_min=-1.0, a_max=1.0)
    return (x * 32767.0).astype(np.int16)


def extract_audio_to_numpy(video_path: str, sr: int = 48000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "pipe:1"
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


def parse_video_id(filename: str) -> str:
    stem = Path(filename).stem
    dot_pos = stem.find(".")
    if dot_pos != -1:
        return stem[:dot_pos]
    return stem


# ============================================================
# Sliding window
# ============================================================
def sliding_window_segments(
    audio_data: np.ndarray,
    sample_rate: int,
    window_sec: float,
    hop_sec: float,
) -> List[Tuple[float, float, np.ndarray]]:
    window_samples = int(window_sec * sample_rate)
    hop_samples = int(hop_sec * sample_rate)
    total_samples = len(audio_data)

    if total_samples <= window_samples:
        return [(0.0, total_samples / sample_rate, audio_data)]

    segments = []
    start = 0
    while start < total_samples:
        end = min(start + window_samples, total_samples)
        chunk = audio_data[start:end]
        segments.append((start / sample_rate, end / sample_rate, chunk))
        start += hop_samples
        if end >= total_samples:
            break
    return segments


# ============================================================
# CLAP score for a single shot
# ============================================================
@torch.no_grad()
def calc_shot_score(
    audio_data: np.ndarray,
    text: str,
    clap_model: laion_clap.CLAP_Module,
    audio_sr: int = 48000,
    window_sec: float = 5.0,
    hop_sec: float = 2.5,
    topk: int = 1,
    device: torch.device = torch.device("cpu"),
) -> Optional[float]:
    if not text:
        return None

    text_embed = clap_model.get_text_embedding([text], use_tensor=True)
    text_embed = _l2_normalize(text_embed, dim=-1)

    segments = sliding_window_segments(audio_data, audio_sr, window_sec, hop_sec)
    similarities = []

    for _, _, chunk in segments:
        chunk_2d = chunk.reshape(1, -1)
        audio_q = int16_to_float32(float32_to_int16(chunk_2d))
        audio_tensor = torch.from_numpy(audio_q).float().to(device)
        audio_embed = clap_model.get_audio_embedding_from_data(x=audio_tensor, use_tensor=True)
        audio_embed = _l2_normalize(audio_embed, dim=-1)
        sim = float((audio_embed * text_embed).sum(dim=-1).item())
        similarities.append(sim)

    if not similarities:
        return None

    sorted_sims = sorted(similarities, reverse=True)
    selected = sorted_sims[:topk]
    return float(np.mean(selected))


# ============================================================
# Video-level score
# ============================================================
def calc_video_score(
    video_path: str,
    shot_1_text: str,
    shot_2_text: str,
    clap_model: laion_clap.CLAP_Module,
    audio_sr: int = 48000,
    window_sec: float = 5.0,
    hop_sec: float = 2.5,
    topk: int = 1,
    device: torch.device = torch.device("cpu"),
) -> Optional[float]:
    audio_data = extract_audio_to_numpy(video_path, sr=audio_sr)

    score_1 = calc_shot_score(audio_data, shot_1_text, clap_model, audio_sr, window_sec, hop_sec, topk, device)
    score_2 = calc_shot_score(audio_data, shot_2_text, clap_model, audio_sr, window_sec, hop_sec, topk, device)

    if score_1 is not None and score_2 is not None:
        raw = 0.5 * score_1 + 0.5 * score_2
    elif score_1 is not None:
        raw = score_1
    elif score_2 is not None:
        raw = score_2
    else:
        return None
    return (raw + 1.0) / 2.0


# ============================================================
# Main
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--txt_dir", type=str,
                   default=str(SCRIPT_DIR.parents[1] / "Path" / "Video_Path" / "Text-Audio Consistency"))
    p.add_argument("--text_audio_json", type=str, default=str(TEXT_AUDIO_JSON))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--audio_sr", type=int, default=48000)
    p.add_argument("--window_sec", type=float, default=5.0)
    p.add_argument("--hop_sec", type=float, default=2.5)
    p.add_argument("--topk", type=int, default=1)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    # Step 1: Load text data
    with open(args.text_audio_json, "r", encoding="utf-8") as f:
        text_data = json.load(f)
    text_map: Dict[str, Dict[str, str]] = {}
    for item in text_data:
        text_map[str(item["id"])] = {"shot_1": item["shot_1"], "shot_2": item["shot_2"]}
    print(f"Loaded {len(text_map)} text entries from {args.text_audio_json}")

    # Step 1: Load CLAP model (once)
    print("Loading CLAP model...")
    clap_model = load_laion_clap_from_dir()
    clap_model.eval()
    print(f"CLAP model loaded. Device: {device_str}")

    # Step 2: Process each txt file
    txt_files = sorted(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    print(f"Found {len(txt_files)} video list files\n")

    for txt_file in txt_files:
        print(f"=====================================")
        print(f"Processing: {txt_file.name}")
        print(f"=====================================")

        video_paths = [ln.strip() for ln in txt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not video_paths:
            print(f"Empty list, skipping\n")
            continue

        lines = ["video,score,video_path"]
        all_scores: List[float] = []

        for idx, vp in enumerate(video_paths):
            vid = parse_video_id(Path(vp).name)
            text_entry = text_map.get(vid)

            if text_entry is None:
                print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: NO TEXT (id={vid})")
                lines.append(f"{Path(vp).stem},,{vp}")
                continue

            shot_1_text = text_entry["shot_1"]
            shot_2_text = text_entry["shot_2"]

            try:
                score = calc_video_score(
                    video_path=vp,
                    shot_1_text=shot_1_text,
                    shot_2_text=shot_2_text,
                    clap_model=clap_model,
                    audio_sr=args.audio_sr,
                    window_sec=args.window_sec,
                    hop_sec=args.hop_sec,
                    topk=args.topk,
                    device=device,
                )

                if score is not None:
                    all_scores.append(score)
                    lines.append(f"{Path(vp).stem},{score:.6f},{vp}")
                    print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: score={score:.6f}")
                else:
                    lines.append(f"{Path(vp).stem},,{vp}")
                    print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: BOTH SHOTS EMPTY")

            except Exception as e:
                lines.append(f"{Path(vp).stem},,{vp} ERROR: {str(e).replace(',', ';')}")
                print(f"  [{idx+1}/{len(video_paths)}] {Path(vp).stem}: ERROR {e}")

        lines.append("")
        if all_scores:
            avg = float(np.mean(all_scores))
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {avg:.6f} (n={len(all_scores)})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_path = out_dir / f"score_{txt_file.stem}.txt"
        score_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_path}\n")

    print("All done.")


if __name__ == "__main__":
    main()
