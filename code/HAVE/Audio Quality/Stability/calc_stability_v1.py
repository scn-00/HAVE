# calc_stability.py
# ---------------------------------------------------------------------
# Core Processing Logic (Audio Stability Analysis):
# Evaluate the global temporal stability of audio track in generated videos from four independent dimensions:
# voiceprint, energy, loudness, and spectrum, quantifying whether audio has sudden changes,
# background noise jumps, or timbre collapse.
#
# 1. Audio Parsing and Preprocessing:
#    Use FFmpeg pipeline to directly decode video to mono, 16kHz sampling rate float Numpy array,
#    avoiding intermediate temporary files to improve batch processing efficiency.
#
# 2. Speaker Stability (Weight 30%):
#    Track absolute consistency of speaker identity throughout audio.
#    - Sliding sampling: Extract segments with 1.0s window and 0.5s step sliding along timeline.
#    - Silence filtering: If segment absolute mean is very low (<0.001), consider it silence and skip directly,
#      preventing extraction of background noise features.
#    - Anchor mechanism: Set the first valid speaker embedding extracted as global baseline (Anchor).
#    - Scoring logic: Calculate cosine similarity between all subsequent valid segments and Anchor.
#      * Extract global average similarity (avg_sim) and minimum similarity (min_sim).
#      * Fusion formula: score = 0.6 * avg_sim + 0.4 * min_sim.
#      * Design rationale: Introducing 40% min_sim weight strongly penalizes “local jumps” (e.g., sudden
#        voice change or severe noise intrusion), even if overall average is high, extreme valleys
#        will be effectively penalized.
#
# 3. Energy Stability (Weight 20%):
#    Evaluate microscopic physical energy fluctuation.
#    - Feature extraction: Calculate RMS (root mean square) envelope of entire sequence and perform Min-Max normalization.
#    - Scoring logic: Extract standard deviation of normalized RMS (rms_std), use exponential decay mapping: score = exp(-3.0 * rms_std).
#    - Design rationale: Stable audio background energy distribution should be relatively uniform; excessively high
#      RMS standard deviation means audio has sudden volume explosions or unnatural extreme silence alternation.
#
# 4. Loudness Stability (Weight 25%):
#    Evaluate macroscopic smoothness conforming to human auditory perception (LUFS), compensating for pure RMS's
#    inability to reflect frequency perception differences.
#    - Macro sampling: Use pyloudnorm library, with 3.0s large window and 1.0s step to measure integrated loudness.
#    - Scoring logic:
#      * Extract loudness standard deviation (lufs_std) and range (lufs_range = max - min).
#      * score1 (std penalty) = exp(-0.8 * lufs_std)
#      * score2 (range penalty) = exp(-0.3 * max(0.0, lufs_range - 3.0))
#      * Fusion score: 0.6 * score1 + 0.4 * score2.
#    - Design rationale: Introduces “soft threshold tolerance” (lufs_range - 3.0). Normal human speech loudness
#      fluctuation within 3 LUFS is natural emotional variation, no penalty; only when loudness range exceeds
#      3 LU does exponential penalty begin.
#
# 5. Spectral Stability (Weight 25%):
#    Evaluate temporal coherence of timbre brightness and high-frequency background noise.
#    - Spectral Centroid: Reflects “brightness” centroid position.
#    - Spectral Flux: Degree of change between adjacent frame spectra.
#    - Scoring logic: Extract standard deviations of both (centroid_std, flux_std) and map to 0~1 using exponential.
#      * Fusion score: 0.5 * exp(-centroid_std / 900.0) + 0.5 * exp(-flux_std / 0.6)
#    - Design rationale: When generative model has “background noise sudden change” (e.g., front dull, back suddenly
#      sharp and piercing), frequency centroid and flux standard deviations will rise sharply, this item
#      specifically intercepts such spectral split phenomena.
#
# 6. Anomaly Handling and Fallback (Robustness):
#    - Full silence error: If VoiceEncoder cannot extract any valid Anchor (e.g., pure silence video),
#      directly throw exception and record as ERROR, avoiding meaningless high scores.
#    - Very short video error: If video length insufficient to support at least 2 LUFS sliding windows (<4s),
#      throw exception, preventing statistics (std) from becoming NaN or severely distorted.
#
# ---------------------------------------------------------------------
# Code Description:
#
# Input:
#   - --txt_dir: Folder containing video path lists to be evaluated (.txt).
#   - --out_dir: Result output directory (default Score_v1).
#
# Processing Flow:
#   Load voiceprint model -> Read video list from txt -> Extract audio -> Concurrently compute four dimension metrics -> Fuse scoring and write to CSV
#
# Output:
#   - Generate score_[original_filename].txt, containing comma-separated detailed metrics:
#     video, final_score,
#     spk_avg_sim, spk_min_sim, spk_score,
#     energy_rms_std, energy_score,
#     loud_lufs_std, loud_lufs_range, loud_score,
#     spec_centroid_std, spec_flux_std, spec_score,
#     video_path
#   - File automatically appends ALL_VIDEOS_AVG_SCORE summary statistics at end.
#
# Dependencies:
#   - pip install numpy scipy librosa pyloudnorm resemblyzer tqdm
#   - System needs globally installed ffmpeg
# ---------------------------------------------------------------------
import os
import subprocess
import numpy as np
import librosa
import pyloudnorm as pyln
import re
from pathlib import Path
from resemblyzer import VoiceEncoder, preprocess_wav
from scipy.spatial.distance import cosine
from tqdm import tqdm


# ------------------------------
# Stability score mappings
# ------------------------------
def speaker_score(avg_sim, min_sim):
    return np.clip( 0.6 * avg_sim + 0.4 * min_sim, 0.0, 1.0)


def energy_score(rms_std):
    return float(np.exp(-3.0 * rms_std))


def loudness_score(lufs_std, lufs_range):
    s1 = np.exp(-0.8 * lufs_std)
    s2 = np.exp(-0.3 * max(0.0, lufs_range - 3.0))
    return float(0.6 * s1 + 0.4 * s2)


def spectral_score(centroid_std, flux_std):
    s1 = np.exp(-centroid_std / 900.0)
    s2 = np.exp(-flux_std / 0.6)
    return float(0.5 * s1 + 0.5 * s2)


def extract_audio_to_numpy(video_path: str, sr: int = 16000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "pipe:1"
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


class AudioStabilityAnalyzer:
    def __init__(self):
        print("Loading voiceprint recognition model (Resemblyzer)...")
        self.encoder = VoiceEncoder()
        print("Model loaded.")

    def analyze_speaker_stability(self, audio: np.ndarray, sr: int, window_size=1.0, step_size=0.5):
        wav = preprocess_wav(audio, source_sr=sr)
        embeddings = []

        step = int(step_size * 16000)
        win = int(window_size * 16000)
        anchor = None

        for i in range(0, len(wav) - win + 1, step):
            seg = wav[i:i + win]
            if np.abs(seg).mean() > 0.001:
                emb = self.encoder.embed_utterance(seg)
                embeddings.append(emb)
                if anchor is None:
                    anchor = emb

        if not embeddings or anchor is None:
            raise ValueError("No valid speech segments extracted (possibly all silence/noise level too low)")

        sims = [1 - cosine(anchor, e) for e in embeddings[1:]]
        return float(np.mean(sims)), float(np.min(sims))

    def analyze_energy_stability(self, audio: np.ndarray):
        rms = librosa.feature.rms(y=audio)[0]
        rms_norm = (rms - rms.min()) / (rms.max() - rms.min() + 1e-6)
        return float(np.std(rms_norm))

    def analyze_loudness_stability(self, audio: np.ndarray, sr: int):
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        meter = pyln.Meter(sr)
        win = int(3.0 * sr)
        hop = int(1.0 * sr)

        lufs = []
        for i in range(0, len(audio) - win + 1, hop):
            val = meter.integrated_loudness(audio[i:i + win])
            if np.isfinite(val):
                lufs.append(val)

        if len(lufs) < 2:
            raise ValueError("Audio too short or too quiet, cannot reliably compute loudness statistics")

        return float(np.std(lufs)), float(np.max(lufs) - np.min(lufs))

    def analyze_spectral_stability(self, audio: np.ndarray, sr: int):
        S = np.abs(librosa.stft(audio))
        centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        flux = np.sqrt(np.mean(np.diff(S, axis=1) ** 2, axis=0))
        return float(np.std(centroid)), float(np.std(flux))

    def run_analysis_one_video(self, video_path: str):
        sr = 16000
        audio = extract_audio_to_numpy(video_path, sr=sr)

        if len(audio) == 0 or np.abs(audio).max() < 0.001:
            raise ValueError("No valid audio detected (audio track is silent or has no audio content)")

        avg_sim, min_sim = self.analyze_speaker_stability(audio, sr)
        rms_std = self.analyze_energy_stability(audio)
        lufs_std, lufs_range = self.analyze_loudness_stability(audio, sr)
        cent_std, flux_std = self.analyze_spectral_stability(audio, sr)

        spk_s = float(speaker_score(avg_sim, min_sim))
        en_s = float(energy_score(rms_std))
        loud_s = float(loudness_score(lufs_std, lufs_range))
        spec_s = float(spectral_score(cent_std, flux_std))

        final_score = float(
            0.30 * spk_s +
            0.20 * en_s +
            0.25 * loud_s +
            0.25 * spec_s
        )

        result = {
            "video": video_path,
            "metrics": {
                "speaker": {"avg": avg_sim, "min": min_sim, "score": spk_s},
                "energy": {"rms_std": rms_std, "score": en_s},
                "loudness": {"lufs_std": lufs_std, "lufs_range": lufs_range, "score": loud_s},
                "spectral": {"centroid_std": cent_std, "flux_std": flux_std, "score": spec_s},
            },
            "final_stability_score": final_score,
        }
        return result


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    _have_root = Path(__file__).resolve().parents[2]
    p.add_argument("--txt_dir", type=str,
                    default=str(_have_root / "Path" / "Video_Path" / "Stability"))
    p.add_argument("--out_dir", type=str, default="Score_v1")
    return p.parse_args()


def main():
    args = parse_args()
    SCRIPT_DIR = Path(__file__).resolve().parent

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

    analyzer = AudioStabilityAnalyzer()

    header = [
        "video",
        "final_score",
        "spk_avg_sim", "spk_min_sim", "spk_score",
        "energy_rms_std", "energy_score",
        "loud_lufs_std", "loud_lufs_range", "loud_score",
        "spec_centroid_std", "spec_flux_std", "spec_score",
        "video_path",
    ]

    for txt_file in txt_files:
        if txt_file.name.startswith("score_"):
            continue

        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")
        print(f"=====================================")

        video_lines = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [ln.strip() for ln in video_lines if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        lines = [",".join(header)]
        final_scores = []
        ok_cnt, err_cnt = 0, 0

        for vp in tqdm(videos, desc=f"Scoring {txt_file.name}"):
            stem = Path(vp).stem
            try:
                res = analyzer.run_analysis_one_video(vp)
                m = res["metrics"]
                final = float(res["final_stability_score"])

                if not np.isfinite(final):
                    raise ValueError(f"Final score is abnormal: {final}")

                final_scores.append(final)
                ok_cnt += 1

                row = [
                    stem,
                    f"{final:.6f}",
                    f"{m['speaker']['avg']:.6f}",
                    f"{m['speaker']['min']:.6f}",
                    f"{m['speaker']['score']:.6f}",
                    f"{m['energy']['rms_std']:.6f}",
                    f"{m['energy']['score']:.6f}",
                    f"{m['loudness']['lufs_std']:.6f}",
                    f"{m['loudness']['lufs_range']:.6f}",
                    f"{m['loudness']['score']:.6f}",
                    f"{m['spectral']['centroid_std']:.6f}",
                    f"{m['spectral']['flux_std']:.6f}",
                    f"{m['spectral']['score']:.6f}",
                    vp
                ]
                lines.append(",".join(row))
                print(f"[OK] {stem}: {final:.3f}")

            except Exception as e:
                err_cnt += 1
                err_msg = str(e).replace(",", ";")
                row = [stem] + [err_msg] + [""] * (len(header) - 3) + [vp]
                lines.append(",".join(row))
                print(f"[SKIP] {stem}: {e}")

        lines.append("")
        if final_scores:
            avg_final = float(np.mean(final_scores))
            lines.append(f"ALL_VIDEOS_AVG_SCORE = {avg_final:.6f} (n={len(final_scores)})")
        else:
            lines.append("ALL_VIDEOS_AVG_SCORE = none (n=0)")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {str(score_txt_path)}\n")


if __name__ == "__main__":
    main()
