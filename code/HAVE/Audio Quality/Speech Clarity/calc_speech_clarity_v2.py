"""
===============================================================================
Speech Clarity (Whisper + RoFormer + Active SBR) Evaluation (v2)
===============================================================================

Objective
---------
Compute a comprehensive speech clarity score (c_score) for each video by combining:
1) ASR Intelligibility: Mean Whisper segment confidence (avg_logprob).
2) Mix Clarity (Active SBR): Vocal-to-background loudness ratio computed only
   over active speech intervals after BS-RoFormer vocal separation:
   Active SBR = Active Vocal LUFS - Active Background LUFS

Input / Output
--------------
Input:  --txt_dir containing .txt files with one video path per line
Output: Score_v2/score_{txt_stem}.txt (CSV with per-video results + summary average)

Single Video Pipeline
---------------------
1) Extract mono audio from the video with FFmpeg.
2) Run Whisper ASR to obtain speech segments (start, end, avg_logprob).
3) Run BS-RoFormer vocal separation to obtain vocal and background stems.
4) Concatenate active speech segments on both stems and measure integrated LUFS
   to compute Active SBR.
5) Normalize and fuse:
   - ASR score: avg_logprob mapped from [-1.5, 0.0] -> [0, 1] (clamped)
   - SBR score: active_sbr_db mapped from [-15, +6] -> [0, 1] (clamped)
   - c_score = 0.6 * asr_score + 0.4 * sbr_score
===============================================================================
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import pyloudnorm as pyln
import torch
from audio_separator.separator import Separator
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from download_load_model import load_openai_whisper_from_dir


# =============================================================================
# Utils
# =============================================================================
def run_cmd(cmd: List[str]):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def extract_audio_wav(video_path: str, out_wav: str, sr: int):
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", out_wav,
    ]
    run_cmd(cmd)


# =============================================================================
# Core metrics
# =============================================================================
def calculate_active_sbr(
    vocal_path: str,
    bg_path: str,
    segments: List[Dict],
    sr: int,
) -> Tuple[float, float, float]:
    """
    Concatenate active speech intervals identified by Whisper segments and compute:
    - active_v_lufs
    - active_b_lufs
    - active_sbr = active_v_lufs - active_b_lufs
    """
    meter = pyln.Meter(sr)

    try:
        v_data, _ = librosa.load(vocal_path, sr=sr, mono=True)
        b_data, _ = librosa.load(bg_path, sr=sr, mono=True)
    except Exception as e:
        print(f"[WARN] Failed to load audio stems: {e}")
        return -50.0, -70.0, -70.0

    v_active_chunks = []
    b_active_chunks = []

    for seg in segments or []:
        if "start" not in seg or "end" not in seg:
            continue
        start_idx = max(0, int(float(seg["start"]) * sr))
        end_idx = min(len(v_data), int(float(seg["end"]) * sr))
        if end_idx <= start_idx:
            continue

        v_chunk = v_data[start_idx:end_idx]
        b_chunk = b_data[start_idx:end_idx]
        if len(v_chunk) > 0:
            v_active_chunks.append(v_chunk)
            b_active_chunks.append(b_chunk)

    if not v_active_chunks:
        print("[WARN] No valid speech segments detected by Whisper; using fallback values.")
        return -50.0, -70.0, -70.0

    v_active_full = np.concatenate(v_active_chunks)
    b_active_full = np.concatenate(b_active_chunks)

    def compute_lufs(x: np.ndarray) -> float:
        if x.size == 0 or np.max(np.abs(x)) < 1e-6:
            return -70.0
        return float(meter.integrated_loudness(x.reshape(-1, 1)))

    v_lufs = compute_lufs(v_active_full)
    b_lufs = compute_lufs(b_active_full)
    sbr = v_lufs - b_lufs
    return float(sbr), float(v_lufs), float(b_lufs)


def calculate_comprehensive_clarity(
    avg_logprob: float, sbr_db: float
) -> Tuple[float, float, float]:
    # ASR: -1.5 => 0, 0 => 1
    s_asr = (avg_logprob - (-1.5)) / (0.0 - (-1.5))
    s_asr = float(max(0.0, min(1.0, s_asr)))

    # SBR: -15 => 0, +6 => 1
    s_sbr = (sbr_db - (-15.0)) / (6.0 - (-15.0))
    s_sbr = float(max(0.0, min(1.0, s_sbr)))

    c_score = float(s_asr * 0.6 + s_sbr * 0.4)
    return c_score, s_asr, s_sbr


# =============================================================================
# Separator wrapper
# =============================================================================
def separate_audio_with_separator(
    *,
    wav_path: str,
    out_dir: Path,
    roformer_ckpt: str,
    sample_rate: int = 44100,
) -> Tuple[Path, Path, List[str]]:
    ensure_dir(str(out_dir))

    separator = Separator(
        output_dir=str(out_dir), output_format="WAV", sample_rate=sample_rate
    )
    separator.load_model(roformer_ckpt)
    output_files = separator.separate(wav_path)

    if not output_files or len(output_files) < 2:
        raise RuntimeError(f"Unexpected RoFormer output file count: {output_files}")

    out_paths = [out_dir / f for f in output_files]
    vocal_path = None
    bg_path = None
    for p in out_paths:
        name = p.name.lower()
        if "vocal" in name or "vocals" in name:
            vocal_path = p
        if any(k in name for k in ("inst", "instru", "instrument", "music", "back")):
            bg_path = p

    if vocal_path is None or bg_path is None:
        bg_path = bg_path or out_paths[0]
        vocal_path = vocal_path or out_paths[1]

    return vocal_path, bg_path, output_files


# =============================================================================
# Per-video evaluation
# =============================================================================
def evaluate_video_clarity(
    video_path: str,
    *,
    whisper_model,
    device: str,
    audio_sr: int,
    roformer_ckpt: str,
) -> Dict:
    vp = Path(video_path)
    video_name = vp.stem

    tmp_dir = tempfile.mkdtemp(prefix=f"clarity_{video_name}_")
    try:
        wav_path = Path(tmp_dir) / f"{video_name}.wav"

        # 1) Extract audio
        extract_audio_wav(str(vp), str(wav_path), sr=audio_sr)

        # 2) Whisper ASR
        asr_result = whisper_model.transcribe(
            str(wav_path),
            beam_size=5,
            best_of=5,
            fp16=(device == "cuda"),
        )

        segments = asr_result.get("segments", []) or []
        logprobs = [
            float(s.get("avg_logprob", -float("inf")))
            for s in segments
            if "avg_logprob" in s
        ]
        avg_logprob = float(np.mean(logprobs)) if logprobs else -float("inf")

        # 3) RoFormer vocal separation
        sep_dir = Path(tmp_dir) / "sep"
        vocal_path, bg_path, _output_files = separate_audio_with_separator(
            wav_path=str(wav_path),
            out_dir=sep_dir,
            roformer_ckpt=roformer_ckpt,
            sample_rate=44100,
        )

        # 4) Active SBR over Whisper speech segments
        sbr_db, v_lufs, b_lufs = calculate_active_sbr(
            vocal_path=str(vocal_path),
            bg_path=str(bg_path),
            segments=segments,
            sr=44100,
        )

        # 5) Final composite clarity score
        c_score, asr_part, sbr_part = calculate_comprehensive_clarity(
            avg_logprob, sbr_db
        )

        return {
            "video": str(vp),
            "video_name": video_name,
            "avg_logprob": float(avg_logprob),
            "active_vocal_lufs": float(v_lufs),
            "active_bg_lufs": float(b_lufs),
            "active_sbr_db": float(sbr_db),
            "asr_score": float(asr_part),
            "sbr_score": float(sbr_part),
            "c_score": float(c_score),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# CLI + Batch Main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Speech Clarity Evaluation v2 (Whisper + RoFormer + Active SBR)"
    )
    _have_root = Path(__file__).resolve().parents[2]
    p.add_argument(
        "--txt_dir",
        type=str,
        default=str(_have_root / "Path" / "Video_Path" / "Speech Clarity"),
    )
    p.add_argument("--out_dir", type=str, default="Score_v2")
    p.add_argument(
        "--device", type=str, default=None, help="cuda/cpu (default: auto-detect)"
    )
    p.add_argument("--audio_sr", type=int, default=16000)
    p.add_argument(
        "--roformer_ckpt",
        type=str,
        default="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        help="Checkpoint filename or path passed to audio_separator Separator.load_model()",
    )
    return p.parse_args()


def main():
    args = parse_args()
    SCRIPT_DIR = Path(__file__).resolve().parent

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    txt_files = list(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading Whisper model...")
    whisper_model = load_openai_whisper_from_dir()
    print("Whisper model loaded.\n")

    for txt_file in sorted(txt_files):
        if txt_file.name.startswith("score_"):
            continue

        print("=====================================")
        print(f"Processing list: {txt_file.name}")
        print("=====================================")

        lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [Path(ln.strip()) for ln in lines_in_txt if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        lines = [
            "video,c_score,asr_score,sbr_score,avg_logprob,active_sbr_db,active_vocal_lufs,active_bg_lufs,video_path"
        ]
        finals = []

        for vp in tqdm(videos, desc=f"Scoring {txt_file.name}"):
            try:
                r = evaluate_video_clarity(
                    video_path=str(vp),
                    whisper_model=whisper_model,
                    device=device,
                    audio_sr=args.audio_sr,
                    roformer_ckpt=args.roformer_ckpt,
                )
                finals.append(float(r["c_score"]))
                lines.append(
                    f'{r["video_name"]},'
                    f'{r["c_score"]:.6f},'
                    f'{r["asr_score"]:.6f},'
                    f'{r["sbr_score"]:.6f},'
                    f'{r["avg_logprob"]:.6f},'
                    f'{r["active_sbr_db"]:.6f},'
                    f'{r["active_vocal_lufs"]:.6f},'
                    f'{r["active_bg_lufs"]:.6f},'
                    f'{r["video"]}'
                )
            except Exception as e:
                print(f"\nError processing {vp.name}: {e}")
                lines.append(f"{vp.stem},ERROR,,,,,,,{str(vp)}")

        lines.append("")
        if finals:
            lines.append(
                f"ALL_VIDEOS_AVG_SCORE = {float(np.mean(finals)):.6f} (n={len(finals)})"
            )
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {str(score_txt_path)}\n")


if __name__ == "__main__":
    main()
