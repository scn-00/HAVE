
# ===============================================================================
# Naturalness (NISQA v2) Speech Naturalness and Quality End-to-End Evaluation Script.    VABench
# -- Designed specifically for clean or low-noise scenarios (e.g., podcasts, news, audiobooks, TTS training sets) --
# ===============================================================================

# Design Purpose:
# This solution adopts an “End-to-End” evaluation philosophy: the model evaluates what listeners hear.
# When facing high-quality, high-purity speech scenarios, direct quality assessment of raw audio
# maximizes retention and capture of the original voice's phase, spectrum, and most authentic physical acoustic features.
# This ensures the model's scores are entirely based on absolute listening experience, avoiding variable interference
# from any intermediate processing steps, thus providing the most accurate and objective naturalness measurement
# for high-quality original audio.

# Core Logic: End-to-End Direct Evaluation
# This solution is committed to building an extremely simple and efficient quality evaluation pipeline:

# 1. [Audio Extraction] Extract mono raw audio from input video (default 48kHz sampling rate, matching NISQA's best performance).
# 2. [Full-Dimension Evaluation] Directly feed the complete raw audio into NISQA v2 deep learning acoustic model.
# 3. [Fine-Grained Analysis] In addition to overall subjective listening prediction score (MOS), detect specific sub-dimensions affecting audio quality:
#    - Noise (environmental white noise/background noise level)
#    - Distortion (device-induced clipping/overload/distortion level)
#    - Coloration (room reverberation/frequency response imbalance-induced timbre variation level)
#    - Loudness (overall perceived loudness level)
# 4. [Data Normalization] Output both absolute MOS scores on 1-5 scale, and automatically map normalized to 0-1 range, perfectly integrated into global evaluation dashboard.
# ===============================================================================



import sys
import os
import subprocess
import argparse
import tempfile
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
NISQA_ROOT = PROJECT_ROOT / "pretrained_models" / "NISQA"
sys.path.insert(0, str(NISQA_ROOT))
from nisqa import NISQA_lib as NL


# =============================================================================
# NISQA model loader — Load once, infer in loop
# =============================================================================
class NISQAPredictor:
    def __init__(self, model_path: str, device: str = "auto"):
        if device == "auto":
            self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.dev = torch.device(device)

        checkpoint = torch.load(model_path, map_location=self.dev)
        self.args = checkpoint["args"]

        self.is_dim = self.args.get("model") == "NISQA_DIM"
        self.args["dim"] = self.is_dim
        self.args["double_ended"] = self.args.get("model") == "NISQA_DE"
        if not self.args["double_ended"]:
            self.args["csv_ref"] = None

        model_args = {k: self.args[k] for k in [
            "ms_seg_length", "ms_n_mels",
            "cnn_model", "cnn_c_out_1", "cnn_c_out_2", "cnn_c_out_3",
            "cnn_kernel_size", "cnn_dropout", "cnn_pool_1", "cnn_pool_2", "cnn_pool_3",
            "cnn_fc_out_h",
            "td", "td_sa_d_model", "td_sa_nhead", "td_sa_pos_enc", "td_sa_num_layers",
            "td_sa_h", "td_sa_dropout", "td_lstm_h", "td_lstm_num_layers",
            "td_lstm_dropout", "td_lstm_bidirectional",
            "td_2", "td_2_sa_d_model", "td_2_sa_nhead", "td_2_sa_pos_enc",
            "td_2_sa_num_layers", "td_2_sa_h", "td_2_sa_dropout",
            "td_2_lstm_h", "td_2_lstm_num_layers", "td_2_lstm_dropout",
            "td_2_lstm_bidirectional",
            "pool", "pool_att_h", "pool_att_dropout",
        ]}

        if self.args["model"] == "NISQA":
            self.model = NL.NISQA(**model_args)
        elif self.args["model"] == "NISQA_DIM":
            self.model = NL.NISQA_DIM(**model_args)
        elif self.args["model"] == "NISQA_DE":
            de_keys = ["de_align", "de_align_apply", "de_fuse_dim", "de_fuse"]
            model_args.update({k: self.args[k] for k in de_keys})
            self.model = NL.NISQA_DE(**model_args)
        else:
            raise ValueError(f"Unknown NISQA model type: {self.args['model']}")

        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.dev).eval()

    def predict_file(self, wav_path: str) -> Dict:
        data_dir = os.path.dirname(wav_path)
        file_name = os.path.basename(wav_path)
        df_val = pd.DataFrame([file_name], columns=["deg"])

        ds = NL.SpeechQualityDataset(
            df_val,
            df_con=None,
            data_dir=data_dir,
            filename_column="deg",
            mos_column="predict_only",
            seg_length=self.args["ms_seg_length"],
            max_length=self.args["ms_max_segments"],
            to_memory=None,
            to_memory_workers=None,
            seg_hop_length=self.args["ms_seg_hop_length"],
            transform=None,
            ms_n_fft=self.args["ms_n_fft"],
            ms_hop_length=self.args["ms_hop_length"],
            ms_win_length=self.args["ms_win_length"],
            ms_n_mels=self.args["ms_n_mels"],
            ms_sr=self.args["ms_sr"],
            ms_fmax=self.args["ms_fmax"],
            ms_channel=self.args.get("ms_channel"),
            double_ended=self.args["double_ended"],
            dim=self.args["dim"],
            filename_column_ref=None,
        )

        if self.is_dim:
            NL.predict_dim(self.model, ds, 1, self.dev, num_workers=0)
        else:
            NL.predict_mos(self.model, ds, 1, self.dev, num_workers=0)

        row = ds.df.iloc[0]
        result = {}
        result["mos"] = float(row.get("mos_pred", 2.5))
        if self.is_dim:
            result["noise"] = float(row["noi_pred"]) if "noi_pred" in row else None
            result["distortion"] = float(row["dis_pred"]) if "dis_pred" in row else None
            result["coloration"] = float(row["col_pred"]) if "col_pred" in row else None
            result["loudness"] = float(row["loud_pred"]) if "loud_pred" in row else None
        return result


# =============================================================================
# Utils
# =============================================================================
def extract_audio_wav(video_path: str, out_wav: str, sr: int):
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", out_wav]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def normalize_mos_to_0_1(mos_score: float) -> float:
    clamped_mos = max(1.0, min(5.0, mos_score))
    return (clamped_mos - 1.0) / 4.0


# =============================================================================
# Per-video evaluation (temporary wav, use and delete)
# =============================================================================
def evaluate_one_video(video_path: str, predictor: NISQAPredictor, audio_sr: int) -> Dict:
    vp = Path(video_path)
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = os.path.join(tmp_dir, f"{vp.stem}.wav")
        extract_audio_wav(str(vp), wav_path, sr=audio_sr)
        nisqa_result = predictor.predict_file(wav_path)

    mos_score = nisqa_result.get("mos", 2.5)
    norm_score = normalize_mos_to_0_1(mos_score)

    return {
        "video_name": vp.stem,
        "video_path": str(vp),
        "mos": float(mos_score),
        "norm_score": float(norm_score),
        "noise": nisqa_result.get("noise"),
        "distortion": nisqa_result.get("distortion"),
        "coloration": nisqa_result.get("coloration"),
        "loudness": nisqa_result.get("loudness"),
    }


# =============================================================================
# Args + main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="NISQA-based Naturalness Evaluation")

    p.add_argument("--txt_dir", type=str,
                    default=str(PROJECT_ROOT / "Path" / "Video_Path" / "Naturalness"))
    p.add_argument("--out_dir", type=str, default="Score_v1")
    p.add_argument("--audio_sr", type=int, default=48000)
    p.add_argument("--nisqa_model", type=str,
                    default=str(NISQA_ROOT / "weights" / "nisqa.tar"))

    return p.parse_args()


def main():
    args = parse_args()

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    txt_files = sorted(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading NISQA model...")
    predictor = NISQAPredictor(args.nisqa_model)
    print("NISQA model loaded.\n")

    for txt_file in txt_files:
        if txt_file.name.startswith("score_"):
            continue

        print(f"{'=' * 60}")
        print(f"Processing list: {txt_file.name}")
        print(f"{'=' * 60}")

        video_paths = [ln.strip() for ln in txt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not video_paths:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        header = "video,norm_score_0_1,mos_1_5,noise,distortion,coloration,loudness,video_path"
        lines = [header]
        finals_mos = []
        finals_norm = []

        for idx, vp_str in enumerate(video_paths, 1):
            vp = Path(vp_str)
            print(f"[{idx}/{len(video_paths)}] {vp.name}")

            try:
                r = evaluate_one_video(vp_str, predictor, args.audio_sr)

                finals_mos.append(r["mos"])
                finals_norm.append(r["norm_score"])

                def fmt(v):
                    return f"{v:.4f}" if v is not None else "N/A"

                lines.append(
                    f'{r["video_name"]},'
                    f'{r["norm_score"]:.6f},'
                    f'{r["mos"]:.6f},'
                    f'{fmt(r["noise"])},'
                    f'{fmt(r["distortion"])},'
                    f'{fmt(r["coloration"])},'
                    f'{fmt(r["loudness"])},'
                    f'{r["video_path"]}'
                )
                print(f"  MOS={r['mos']:.3f}  Norm={r['norm_score']:.3f}")

            except Exception as e:
                print(f"  ERROR: {e}")
                lines.append(f"{vp.stem},ERROR,ERROR,ERROR,ERROR,ERROR,ERROR,{vp}")

        lines.append("")
        if finals_mos:
            lines.append(f"ALL_VIDEOS_AVG_MOS_1_5 = {float(np.mean(finals_mos)):.6f} (n={len(finals_mos)})")
            lines.append(f"ALL_VIDEOS_AVG_NORM_0_1 = {float(np.mean(finals_norm)):.6f} (n={len(finals_norm)})")
        else:
            lines.append("ALL_VIDEOS_AVG = none")

        score_path = out_dir / f"score_{txt_file.stem}.txt"
        score_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_path}\n")


if __name__ == "__main__":
    main()
