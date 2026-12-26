"""
===============================================================================
Hybrid Naturalness (DNSMOS + RoFormer + UTMOS) Speech Naturalness Evaluation (v2)
-- Designed for complex acoustic scenes (BGM, outdoor noise, wild audio) --
===============================================================================

Overview:
In complex acoustic scenes, background music or ambient noise can severely
degrade conventional speech quality predictors. Conversely, blindly applying
vocal separation to every clip introduces separation artifacts on clean speech.

Core Logic — Smart Routing:
1. Audio Extraction: Extract mono audio from the input video via FFmpeg.
2. Environment Probing: Run Microsoft DNSMOS to obtain the background noise
   quality score (BAK).
3. Dynamic Routing:
   - Clean scene (BAK >= bak_threshold, default 4.0): Skip vocal separation
     and evaluate the original audio directly.
   - Noisy/BGM scene (BAK < bak_threshold): Separate vocals with BS-RoFormer.
4. Vocal Scoring: Score the selected vocal track with UTMOS and linearly map
   the 1-5 MOS prediction to [0, 1] via (utmos - 1.0) / 4.0.
===============================================================================
"""

import argparse
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from audio_separator.separator import Separator
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from download_load_model import load_speechmos_utmos_from_dir
    HAS_LOCAL_UTMOS = True
except Exception:
    HAS_LOCAL_UTMOS = False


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
# Module 1: DNSMOS (Background Noise Evaluator)
# =============================================================================
SAMPLING_RATE = 16000
INPUT_LENGTH = 9.01

ssl._create_default_https_context = ssl._create_unverified_context
MODELS = {
    "sig_bak_ovr.onnx": "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
    "model_v8.onnx": "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/model_v8.onnx",
}


def download_dnsmos_models(save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in MODELS.items():
        dest_path = save_dir / filename
        if not dest_path.exists():
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(url, filename=dest_path)


class DNSMOSScorer:
    def __init__(self, model_dir: Path):
        download_dnsmos_models(model_dir)
        self.onnx_sess = ort.InferenceSession(str(model_dir / "sig_bak_ovr.onnx"))
        self.p808_onnx_sess = ort.InferenceSession(str(model_dir / "model_v8.onnx"))

    def audio_melspec(self, audio, n_mels=120, frame_size=320, hop_length=160, sr=16000):
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_fft=frame_size + 1, hop_length=hop_length, n_mels=n_mels
        )
        mel_spec = (librosa.power_to_db(mel_spec, ref=np.max) + 40) / 40
        return mel_spec.T

    def get_polyfit_val(self, sig, bak, ovr):
        p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
        return p_sig(sig), p_bak(bak), p_ovr(ovr)

    def compute_score(self, audio_path: str) -> Dict:
        aud, input_fs = sf.read(audio_path)
        audio = (
            librosa.resample(aud, orig_sr=input_fs, target_sr=SAMPLING_RATE)
            if input_fs != SAMPLING_RATE
            else aud
        )

        len_samples = int(INPUT_LENGTH * SAMPLING_RATE)
        if len(audio) < len_samples:
            audio = np.pad(audio, (0, len_samples - len(audio)), mode="constant")

        num_hops = int(np.floor(len(audio) / SAMPLING_RATE) - INPUT_LENGTH) + 1
        hop_len_samples = SAMPLING_RATE

        predicted_bak_seg = []
        predicted_ovr_seg = []

        for idx in range(num_hops):
            audio_seg = audio[
                int(idx * hop_len_samples) : int((idx + INPUT_LENGTH) * hop_len_samples)
            ]
            if len(audio_seg) < len_samples:
                continue

            input_features = np.array(audio_seg).astype("float32")[np.newaxis, :]
            oi = {"input_1": input_features}
            mos_sig_raw, mos_bak_raw, mos_ovr_raw = self.onnx_sess.run(None, oi)[0][0]
            _, mos_bak, mos_ovr = self.get_polyfit_val(
                mos_sig_raw, mos_bak_raw, mos_ovr_raw
            )

            predicted_bak_seg.append(mos_bak)
            predicted_ovr_seg.append(mos_ovr)

        return {
            "BAK": float(np.mean(predicted_bak_seg)) if predicted_bak_seg else 1.0,
            "OVRL": float(np.mean(predicted_ovr_seg)) if predicted_ovr_seg else 1.0,
        }


# =============================================================================
# Module 2: RoFormer (Vocal Separator)
# =============================================================================
def separate_audio_with_separator(
    wav_path: str, out_dir: Path, roformer_ckpt: str, sample_rate: int = 44100
) -> str:
    ensure_dir(str(out_dir))
    separator = Separator(
        output_dir=str(out_dir), output_format="WAV", sample_rate=sample_rate
    )
    separator.load_model(roformer_ckpt)
    output_files = separator.separate(wav_path)

    out_paths = [out_dir / f for f in output_files]
    vocal_path = None

    for p in out_paths:
        name = p.name.lower()
        if "vocal" in name or "vocals" in name:
            vocal_path = str(p)
            break

    if vocal_path is None and len(out_paths) >= 2:
        vocal_path = str(out_paths[1])

    return vocal_path


# =============================================================================
# Module 3: UTMOS (Naturalness Predictor)
# =============================================================================
def load_utmos_predictor(device: str):
    if HAS_LOCAL_UTMOS:
        print("Loading local UTMOS model...")
        model = load_speechmos_utmos_from_dir()
    else:
        print("Loading UTMOS from torch.hub...")
        model = torch.hub.load(
            "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
        )
    return model.to(device).eval()


def compute_utmos(audio_path: str, utmos_predictor, device: str) -> float:
    wave, sr = librosa.load(audio_path, sr=None, mono=True)
    wave_tensor = torch.from_numpy(wave).unsqueeze(0).to(device)
    with torch.no_grad():
        score_tensor = utmos_predictor(wave_tensor, sr)
        return float(score_tensor.item())


# =============================================================================
# Core Pipeline
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Hybrid Naturalness Evaluator v2 (DNSMOS + RoFormer + UTMOS)"
    )
    _have_root = Path(__file__).resolve().parents[2]
    p.add_argument(
        "--txt_dir",
        type=str,
        default=str(_have_root / "Path" / "Video_Path" / "Naturalness"),
    )
    p.add_argument("--out_dir", type=str, default="Score_v2")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--audio_sr", type=int, default=16000)
    p.add_argument(
        "--dnsmos_dir",
        type=str,
        default=str(_have_root / "pretrained_models" / "DNSMOS"),
    )
    p.add_argument(
        "--roformer_ckpt",
        type=str,
        default="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    )
    p.add_argument(
        "--bak_threshold",
        type=float,
        default=4.0,
        help="Skip vocal separation when DNSMOS BAK >= threshold (default: 4.0)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    SCRIPT_DIR = Path(__file__).resolve().parent
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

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

    dnsmos_dir = Path(args.dnsmos_dir)
    if not dnsmos_dir.is_absolute():
        dnsmos_dir = (SCRIPT_DIR / dnsmos_dir).resolve()

    print("Loading Models...")
    dnsmos_scorer = DNSMOSScorer(dnsmos_dir)
    utmos_predictor = load_utmos_predictor(device)
    print("All models loaded. Starting evaluation...\n")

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

        lines = ["video,utmos_score,used_separation,dnsmos_bak,dnsmos_ovrl,video_path"]
        finals_utmos = []

        for vp in tqdm(videos, desc=f"Scoring {txt_file.name}"):
            video_name = vp.stem
            tmp_dir = tempfile.mkdtemp(prefix=f"nat_{video_name}_")
            wav_path = os.path.join(tmp_dir, f"{video_name}.wav")

            try:
                # Step 1: Extract raw mono audio
                extract_audio_wav(str(vp), wav_path, sr=args.audio_sr)

                # Step 2: Probe background noise via DNSMOS
                dnsmos_res = dnsmos_scorer.compute_score(wav_path)
                bak_score = dnsmos_res["BAK"]
                ovrl_score = dnsmos_res["OVRL"]

                # Step 3: Smart Routing
                if bak_score >= args.bak_threshold:
                    target_vocal_path = wav_path
                    used_sep = False
                else:
                    sep_out_dir = Path(tmp_dir) / "separated"
                    target_vocal_path = separate_audio_with_separator(
                        wav_path, sep_out_dir, args.roformer_ckpt
                    )
                    used_sep = True

                # Step 4: UTMOS scoring mapped to [0, 1]
                utmos_raw = compute_utmos(target_vocal_path, utmos_predictor, device)
                utmos_score = (utmos_raw - 1.0) / 4.0
                finals_utmos.append(utmos_score)

                lines.append(
                    f"{video_name},"
                    f"{utmos_score:.4f},"
                    f"{used_sep},"
                    f"{bak_score:.4f},"
                    f"{ovrl_score:.4f},"
                    f"{str(vp)}"
                )
            except Exception as e:
                print(f"\nError processing {vp.name}: {e}")
                lines.append(f"{video_name},ERROR,,,,{str(vp)}")
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        lines.append("")
        if finals_utmos:
            lines.append(
                f"ALL_VIDEOS_AVG_UTMOS = {float(np.mean(finals_utmos)):.6f} (n={len(finals_utmos)})"
            )
            lines.append(f"Threshold Used: BAK >= {args.bak_threshold}")
        else:
            lines.append("ALL_VIDEOS_AVG_UTMOS = none")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {str(score_txt_path)}\n")


if __name__ == "__main__":
    main()
