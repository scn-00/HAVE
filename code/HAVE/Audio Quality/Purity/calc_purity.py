"""
===============================================================================
Residual Noise Purity (RoFormer Denoise) Scoring
===============================================================================

Calculate "purity/residual noise" metrics for each video:
- Use RoFormer Denoise model to output "clean speech/content" (content stem)
- Calculate residual_noise = original audio - content stem
- Compute SNR, noise ratio, and other metrics

Input: --txt_dir points to a directory containing .txt files with video path lists (one video absolute path per line)
Output: score_{list_name}.txt and score_{list_name}.json in the Score/ directory
===============================================================================
"""

import os
import subprocess
import argparse
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict

import numpy as np
import torch
import torchaudio

from audio_separator.separator import Separator


# =============================================================================
# Utils
# =============================================================================
def _match_channels(stem: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if stem.shape[0] == ref.shape[0]:
        return stem
    if stem.shape[0] == 2 and ref.shape[0] == 1:
        return torch.mean(stem, dim=0, keepdim=True)
    if stem.shape[0] == 1 and ref.shape[0] == 2:
        return stem.repeat(2, 1)
    return torch.mean(stem, dim=0, keepdim=True)


def classify_purity(snr_db: float) -> float:
    if snr_db >= 35:
        raw = 4
    elif snr_db >= 25:
        raw = 3
    elif snr_db >= 15:
        raw = 2
    elif snr_db >= 10:
        raw = 1
    else:
        raw = 0
    return raw / 4.0


# =============================================================================
# Per-video evaluation
# =============================================================================
def evaluate_video_purity(
    video_path: str,
    *,
    audio_sr: int,
    separator: Separator,
    tmp_dir: str,
) -> Dict:
    vp = Path(video_path)
    video_name = vp.stem

    # 1) Extract wav to temp file (Separator requires file input)
    tmp_wav = os.path.join(tmp_dir, f"{video_name}.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1",
         "-ar", str(audio_sr), "-f", "wav", tmp_wav],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    try:
        # 2) Separate with pre-loaded model
        output_files = separator.separate(tmp_wav)
        if not output_files:
            raise RuntimeError("Separator.separate() returned empty output list")
        out_paths = [os.path.join(tmp_dir, f) for f in output_files]

        # 3) Intelligently match content stem (clean speech)
        content_stem_path = None
        for path in out_paths:
            if any(kw in path.lower() for kw in ["vocals", "dry", "clean"]):
                content_stem_path = path
                break
        if not content_stem_path:
            for path in out_paths:
                if not any(kw in path.lower() for kw in ["noise", "instrumental", "reverb"]):
                    content_stem_path = path
                    break
        if not content_stem_path:
            raise ValueError(f"Unable to automatically identify clean speech file. Model output: {out_paths}")

        # 4) Compute residual noise metrics in memory
        orig_waveform, orig_sr = torchaudio.load(tmp_wav)
        orig_waveform = orig_waveform.to(torch.float32)

        stem_waveform, stem_sr = torchaudio.load(content_stem_path)
        stem_waveform = stem_waveform.to(torch.float32)
        if stem_sr != orig_sr:
            stem_waveform = torchaudio.transforms.Resample(stem_sr, orig_sr)(stem_waveform)
        stem_waveform = _match_channels(stem_waveform, orig_waveform)

        min_len = min(orig_waveform.shape[1], stem_waveform.shape[1])
        orig_waveform = orig_waveform[:, :min_len]
        residual_noise = orig_waveform - stem_waveform[:, :min_len]

        rms_orig = torch.sqrt(torch.mean(orig_waveform ** 2)).item()
        rms_noise = torch.sqrt(torch.mean(residual_noise ** 2)).item()
        snr_db = 20 * np.log10(rms_orig / (rms_noise + 1e-12)) if rms_noise > 0 else 100.0
        noise_ratio = (rms_noise / rms_orig) * 100 if rms_orig > 0 else 0.0

        return {
            "video_name": video_name,
            "snr_db": float(snr_db),
            "noise_rms": float(rms_noise),
            "original_rms": float(rms_orig),
            "noise_ratio": float(noise_ratio),
        }
    finally:
        # 5) Clean up: delete all temporary files generated for this video
        for f in os.listdir(tmp_dir):
            fp = os.path.join(tmp_dir, f)
            if os.path.isfile(fp):
                os.remove(fp)


# =============================================================================
# Args + main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser()
    _have_root = Path(__file__).resolve().parents[2]
    p.add_argument("--txt_dir", type=str,
                   default=str(_have_root / "Path" / "Video_Path" / "Purity"))
    p.add_argument("--out_dir", type=str, default="Score")
    p.add_argument("--audio_sr", type=int, default=16000)
    p.add_argument("--roformer_ckpt", type=str,
                   default="denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt")
    p.add_argument("--sep_out_sr", type=int, default=44100)
    return p.parse_args()


def main():
    args = parse_args()
    SCRIPT_DIR = Path(__file__).resolve().parent

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    txt_files = [f for f in sorted(txt_dir.glob("*.txt")) if not f.name.startswith("score_")]
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load Separator model ONCE
    tmp_dir = tempfile.mkdtemp(prefix="purity_sep_")

    print("Loading Separator model...")
    separator = Separator(output_dir=tmp_dir, output_format="WAV", sample_rate=args.sep_out_sr)
    separator.load_model(args.roformer_ckpt)
    print("Model loaded successfully.\n")

    try:
        for txt_file in txt_files:
            print(f"=====================================")
            print(f"Processing list: {txt_file.name}")
            print(f"=====================================")

            lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
            videos = [Path(ln.strip()) for ln in lines_in_txt if ln.strip()]

            if not videos:
                print(f"Empty list, skipping {txt_file.name}\n")
                continue

            lines = ["video,score,snr_db,noise_ratio,noise_rms,original_rms,video_path"]
            scores = []
            snrs = []
            noise_ratios = []

            for vp in videos:
                try:
                    r = evaluate_video_purity(
                        video_path=str(vp),
                        audio_sr=args.audio_sr,
                        separator=separator,
                        tmp_dir=tmp_dir,
                    )

                    s_score = classify_purity(r["snr_db"])
                    video_name = r["video_name"]

                    scores.append(s_score)
                    snrs.append(r["snr_db"])
                    noise_ratios.append(r["noise_ratio"])

                    lines.append(
                        f'{video_name},'
                        f'{s_score:.4f},'
                        f'{r["snr_db"]:.6f},'
                        f'{r["noise_ratio"]:.6f},'
                        f'{r["noise_rms"]:.8f},'
                        f'{r["original_rms"]:.8f},'
                        f'{vp}'
                    )
                    print(f"[OK] {video_name} -> score={s_score:.4f}, snr_db={r['snr_db']:.2f}")

                except Exception as e:
                    video_name = Path(vp).stem
                    lines.append(f'{video_name},ERROR,ERROR,ERROR,ERROR,ERROR,{vp}')
                    print(f"[ERROR] {video_name}: {e}")

            lines.append("")
            if scores:
                lines.append(f"ALL_VIDEOS_AVG_SCORE = {float(np.mean(scores)):.6f} (n={len(scores)})")
                lines.append(f"ALL_VIDEOS_AVG_SNR_DB = {float(np.mean(snrs)):.6f} (n={len(snrs)})")
            else:
                lines.append("ALL_VIDEOS_AVG_SCORE = none")
                lines.append("ALL_VIDEOS_AVG_SNR_DB = none")

            score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
            score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"Saved: {score_txt_path}\n")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
