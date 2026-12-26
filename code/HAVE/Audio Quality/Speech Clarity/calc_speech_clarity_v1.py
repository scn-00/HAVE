"""
===============================================================================
DNSMOS-based Speech Clarity Scoring: Using DNSMOS model to evaluate speech clarity  VABench
===============================================================================

Objective
----
Use Microsoft DNSMOS model to evaluate speech clarity of videos.
DNSMOS provides three dimensions of scoring:
1) OVRL (Overall): Overall quality MOS score
2) SIG (Signal): Speech signal quality (no distortion)
3) BAK (Background): Background noise quality (no noise)

Input/Output
---------
Input: Several .txt files in txt_dir, each .txt has one video path per line
Output: Score/score_{txt_filename}.txt, one result line per video + average score for all videos

Single Video Processing Flow
--------------
1) Extract audio from video to memory (ffmpeg pipe, 16kHz mono)

2) DNSMOS Scoring
   - Use ONNX Runtime to load DNSMOS model
   - Segment audio for evaluation (9.01 seconds per segment)
   - Calculate four metrics: OVRL, SIG, BAK, P808_MOS

3) Normalize to get comprehensive clarity score C-Score
   - Normalize DNSMOS 1-5 score to 0-1: (score - 1) / 4
   - C-Score = OVRL × 0.5 + SIG × 0.3 + BAK × 0.2 (using fixed weights)

Dependencies
----
- ffmpeg / ffprobe
- onnxruntime, librosa, numpy
- DNSMOS pretrained model (ONNX format)

===============================================================================
"""

import sys
import subprocess
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import os

import numpy as np
import librosa
import onnxruntime as ort
from tqdm import tqdm

import urllib.request
# =============================================================================
# Constants
# =============================================================================
SAMPLING_RATE = 16000
INPUT_LENGTH = 9.01  # seconds

import ssl

ssl._create_default_https_context = ssl._create_unverified_context

MODELS = {
    "sig_bak_ovr.onnx": "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
    "model_v8.onnx": "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/model_v8.onnx",
}


def download_file(url: str, dest_path: str):
    """Download file and show progress bar"""
    print(f"Downloading {Path(dest_path).name}...")

    class DownloadProgressBar(tqdm):
        def update_to(self, b=1, bsize=1, tsize=None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)

    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=dest_path, reporthook=t.update_to)


def download():
    project_root = Path(__file__).resolve().parents[2]
    save_dir = project_root / "pretrained_models" / "DNSMOS"
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading DNSMOS models to: {save_dir}")
    print("=" * 60)

    for filename, url in MODELS.items():
        dest_path = save_dir / filename

        if dest_path.exists():
            print(f"✓ {filename} already exists, skipping...")
            continue

        try:
            download_file(url, str(dest_path))
            print(f"✓ {filename} downloaded successfully!")
        except Exception as e:
            print(f"✗ Failed to download {filename}: {e}")
            sys.exit(1)

    print("=" * 60)
    print("✓ All models downloaded successfully!")

# =============================================================================
# Utils
# =============================================================================
def extract_audio_to_numpy(video_path: str, sr: int = 16000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "pipe:1"
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    audio_np = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return audio_np

# =============================================================================
# DNSMOS Score Computer
# =============================================================================
class DNSMOSScorer:
    """DNSMOS Scorer"""

    def __init__(self, primary_model_path: str, p808_model_path: str):
        download()
        if not os.path.exists(primary_model_path):
            raise FileNotFoundError(f"Primary model not found: {primary_model_path}")
        if not os.path.exists(p808_model_path):
            raise FileNotFoundError(f"P.808 model not found: {p808_model_path}")

        self.onnx_sess = ort.InferenceSession(primary_model_path)
        self.p808_onnx_sess = ort.InferenceSession(p808_model_path)

    def audio_melspec(self, audio, n_mels=120, frame_size=320, hop_length=160, sr=16000, to_db=True):
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_fft=frame_size+1, hop_length=hop_length, n_mels=n_mels
        )
        if to_db:
            mel_spec = (librosa.power_to_db(mel_spec, ref=np.max) + 40) / 40
        return mel_spec.T

    def get_polyfit_val(self, sig, bak, ovr, is_personalized_MOS=False):
        if is_personalized_MOS:
            p_ovr = np.poly1d([-0.00533021,  0.005101,  1.18058466, -0.11236046])
            p_sig = np.poly1d([-0.01019296,  0.02751166,  1.19576786, -0.24348726])
            p_bak = np.poly1d([-0.04976499,  0.44276479, -0.1644611,  0.96883132])
        else:
            p_ovr = np.poly1d([-0.06766283,  1.11546468,  0.04602535])
            p_sig = np.poly1d([-0.08397278,  1.22083953,  0.0052439])
            p_bak = np.poly1d([-0.13166888,  1.60915514, -0.39604546])

        sig_poly = p_sig(sig)
        bak_poly = p_bak(bak)
        ovr_poly = p_ovr(ovr)

        return sig_poly, bak_poly, ovr_poly

    def compute_score(self, audio: np.ndarray, is_personalized_MOS=False) -> Dict:
        actual_audio_len = len(audio)
        len_samples = int(INPUT_LENGTH * SAMPLING_RATE)

        while len(audio) < len_samples:
            audio = np.append(audio, audio)

        num_hops = int(np.floor(len(audio) / SAMPLING_RATE) - INPUT_LENGTH) + 1
        hop_len_samples = SAMPLING_RATE

        predicted_mos_sig_seg_raw = []
        predicted_mos_bak_seg_raw = []
        predicted_mos_ovr_seg_raw = []
        predicted_mos_sig_seg = []
        predicted_mos_bak_seg = []
        predicted_mos_ovr_seg = []
        predicted_p808_mos = []

        for idx in range(num_hops):
            audio_seg = audio[int(idx * hop_len_samples): int((idx + INPUT_LENGTH) * hop_len_samples)]

            if len(audio_seg) < len_samples:
                continue

            input_features = np.array(audio_seg).astype('float32')[np.newaxis, :]
            p808_input_features = np.array(
                self.audio_melspec(audio=audio_seg[:-160])
            ).astype('float32')[np.newaxis, :, :]

            oi = {'input_1': input_features}
            p808_oi = {'input_1': p808_input_features}

            p808_mos = self.p808_onnx_sess.run(None, p808_oi)[0][0][0]
            mos_sig_raw, mos_bak_raw, mos_ovr_raw = self.onnx_sess.run(None, oi)[0][0]

            mos_sig, mos_bak, mos_ovr = self.get_polyfit_val(
                mos_sig_raw, mos_bak_raw, mos_ovr_raw, is_personalized_MOS
            )

            predicted_mos_sig_seg_raw.append(mos_sig_raw)
            predicted_mos_bak_seg_raw.append(mos_bak_raw)
            predicted_mos_ovr_seg_raw.append(mos_ovr_raw)
            predicted_mos_sig_seg.append(mos_sig)
            predicted_mos_bak_seg.append(mos_bak)
            predicted_mos_ovr_seg.append(mos_ovr)
            predicted_p808_mos.append(p808_mos)

        result = {
            'len_in_sec': actual_audio_len / SAMPLING_RATE,
            'sr': SAMPLING_RATE,
            'num_hops': num_hops,
            'OVRL_raw': float(np.mean(predicted_mos_ovr_seg_raw)),
            'SIG_raw': float(np.mean(predicted_mos_sig_seg_raw)),
            'BAK_raw': float(np.mean(predicted_mos_bak_seg_raw)),
            'OVRL': float(np.mean(predicted_mos_ovr_seg)),
            'SIG': float(np.mean(predicted_mos_sig_seg)),
            'BAK': float(np.mean(predicted_mos_bak_seg)),
            'P808_MOS': float(np.mean(predicted_p808_mos)),
        }

        return result

# =============================================================================
# Clarity Score Calculation
# =============================================================================
def calculate_clarity_score_from_dnsmos(dnsmos_result: Dict) -> Tuple[float, float, float, float]:
    ovrl = dnsmos_result['OVRL']
    sig = dnsmos_result['SIG']
    bak = dnsmos_result['BAK']

    ovrl_score = (ovrl - 1.0) / 4.0
    sig_score = (sig - 1.0) / 4.0
    bak_score = (bak - 1.0) / 4.0

    c_score = ovrl_score * 0.5 + sig_score * 0.3 + bak_score * 0.2

    return c_score, ovrl_score, sig_score, bak_score

def speech_clarity_level(c_score: float) -> int:
    if c_score >= 0.625:
        return 4
    elif c_score >= 0.5:
        return 3
    elif c_score >= 0.375:
        return 2
    elif c_score >= 0.25:
        return 1
    else:
        return 0

# =============================================================================
# Per-video evaluation
# =============================================================================
def evaluate_video_clarity_dnsmos(
    video_path: str,
    *,
    dnsmos_scorer: DNSMOSScorer,
    is_personalized_MOS: bool = False,
) -> Dict:
    vp = Path(video_path)
    video_name = vp.stem

    audio = extract_audio_to_numpy(str(vp), sr=SAMPLING_RATE)

    dnsmos_result = dnsmos_scorer.compute_score(audio, is_personalized_MOS)

    c_score, ovrl_score, sig_score, bak_score = calculate_clarity_score_from_dnsmos(dnsmos_result)
    level_score = speech_clarity_level(c_score)

    return {
        "video": str(vp),
        "video_name": video_name,
        "level_score": level_score,
        "c_score": c_score,
        "ovrl_score": ovrl_score,
        "sig_score": sig_score,
        "bak_score": bak_score,
        "dnsmos_ovrl": dnsmos_result['OVRL'],
        "dnsmos_sig": dnsmos_result['SIG'],
        "dnsmos_bak": dnsmos_result['BAK'],
        "dnsmos_p808": dnsmos_result['P808_MOS'],
    }

# =============================================================================
# Args + multi-video main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="DNSMOS-based Speech Clarity Evaluation")
    project_root = Path(__file__).resolve().parents[2]

    p.add_argument("--txt_dir", type=str,
                   default=f"{project_root}/Path/Video_Path/Speech Clarity",
                   help="Directory containing video path list txt files")
    p.add_argument("--out_dir", type=str, default="Score_v1",
                   help="Output score file directory")

    p.add_argument("--primary_model", type=str,
                   default=f"{project_root}/pretrained_models/DNSMOS/sig_bak_ovr.onnx",
                   help="DNSMOS primary model path")
    p.add_argument("--p808_model", type=str,
                   default=f"{project_root}/pretrained_models/DNSMOS/model_v8.onnx",
                   help="DNSMOS P.808 model path")
    p.add_argument("--personalized_MOS", action="store_true",
                   help="Use personalized MOS scoring")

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

    print("\nUsing fixed weight configuration:")
    print("  OVRL: 0.50 (overall quality)")
    print("  SIG:  0.30 (signal quality)")
    print("  BAK:  0.20 (background quality)")
    print("  Score range: 0-1\n")

    print("Loading DNSMOS models...")
    dnsmos_scorer = DNSMOSScorer(args.primary_model, args.p808_model)
    print("DNSMOS models loaded successfully!\n")

    for txt_file in sorted(txt_files):
        if txt_file.name.startswith("score_"):
            continue

        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")
        print(f"=====================================")

        lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [Path(ln.strip()) for ln in lines_in_txt if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        lines = [
            "video,level_score,c_score,ovrl_score,sig_score,bak_score,"
            "dnsmos_ovrl,dnsmos_sig,dnsmos_bak,dnsmos_p808,video_path"
        ]
        finals = []

        for vp in tqdm(videos, desc=f"Scoring {txt_file.name}"):
            try:
                r = evaluate_video_clarity_dnsmos(
                    video_path=str(vp),
                    dnsmos_scorer=dnsmos_scorer,
                    is_personalized_MOS=args.personalized_MOS,
                )
                finals.append(float(r["c_score"]))

                lines.append(
                    f'{r["video_name"]},'
                    f'{r["level_score"]},'
                    f'{r["c_score"]:.6f},'
                    f'{r["ovrl_score"]:.6f},'
                    f'{r["sig_score"]:.6f},'
                    f'{r["bak_score"]:.6f},'
                    f'{r["dnsmos_ovrl"]:.6f},'
                    f'{r["dnsmos_sig"]:.6f},'
                    f'{r["dnsmos_bak"]:.6f},'
                    f'{r["dnsmos_p808"]:.6f},'
                    f'{r["video"]}'
                )
            except Exception as e:
                print(f"\nError processing {vp.name}: {e}")
                continue

        lines.append("")
        if finals:
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {float(np.mean(finals)):.6f} (n={len(finals)})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {str(score_txt_path)}\n")


if __name__ == "__main__":
    main()
