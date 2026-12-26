# calc_stability_v2.py
# ---------------------------------------------------------------------
# Core Processing Logic (Audio Stability Analysis — Enhanced v2):
# Evaluates global temporal stability of the generated audio track by combining
# first-order derivative smoothness analysis and abrupt-change detection across
# four acoustic aspects: speaker timbre, energy, loudness, and spectral profile.
#
# 1. In-memory Audio Decoding:
#    Decodes mono 16kHz PCM audio via FFmpeg pipe directly into a float32 NumPy
#    array without creating temporary disk files.
#
# 2. Speaker Stability (base weight 35%):
#    - Global mean embedding across active windows serves as the speaker anchor.
#    - Combines global mean similarity (35%), worst-case minimum similarity (25%),
#      first-order difference smoothness (20%), and >1.5*sigma abrupt jump penalty (20%).
#
# 3. Energy Stability (base weight 15%):
#    - Uses coefficient of variation (CV = std / mean) for scale-invariant energy
#      dispersion (40%), normalized RMS derivative smoothness (30%), and abrupt
#      jump penalty (30%).
#
# 4. Loudness Stability (base weight 10%):
#    - Filters non-finite (-inf) silent windows before computing LUFS dispersion
#      (30%), soft-thresholded dynamic range above 5.0 LU (20%), derivative
#      smoothness (30%), and abrupt jump penalty (20%).
#
# 5. Spectral Stability (base weight 40%):
#    - Evaluates spectral centroid and onset flux dispersion, derivative
#      smoothness, and combined abrupt jump ratio (20% each).
#
# 6. Fault Tolerance & Dynamic Reweighting:
#    - Each sub-aspect runs independently; if an aspect fails (e.g. non-speech clip
#      with no valid speaker segments), remaining valid aspects are proportionally
#      reweighted. Baseline weights: 0.35*Speaker + 0.15*Energy + 0.10*Loudness + 0.40*Spectral.
#
# Input / Output:
#   --txt_dir: Directory containing .txt video lists (default: HAVE/Path/Video_Path/Stability)
#   --out_dir: Output directory (default: Score_v2)
# ---------------------------------------------------------------------
import argparse
import subprocess
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
from resemblyzer import VoiceEncoder, preprocess_wav
from scipy.spatial.distance import cosine


# ------------------------------
# Stability score mappings
# ------------------------------
def speaker_score(avg_sim, min_sim, smoothness, abrupt_ratio):
    s1 = avg_sim
    s2 = min_sim
    s3 = np.exp(-10.0 * smoothness)
    s4 = np.exp(-5.0 * abrupt_ratio)
    score = 0.35 * s1 + 0.25 * s2 + 0.20 * s3 + 0.20 * s4
    return np.clip(score, 0.0, 1.0)


def energy_score(rms_cv, smoothness, abrupt_ratio):
    s1 = np.exp(-2.0 * rms_cv)
    s2 = np.exp(-15.0 * smoothness)
    s3 = np.exp(-5.0 * abrupt_ratio)
    return float(0.4 * s1 + 0.3 * s2 + 0.3 * s3)


def loudness_score(lufs_std, lufs_range, smoothness, abrupt_ratio):
    s1 = np.exp(-0.5 * lufs_std)
    s2 = np.exp(-0.3 * max(0.0, lufs_range - 5.0))
    s3 = np.exp(-1.0 * smoothness)
    s4 = np.exp(-5.0 * abrupt_ratio)
    return float(0.3 * s1 + 0.2 * s2 + 0.3 * s3 + 0.2 * s4)


def spectral_score(centroid_std, flux_std, centroid_smoothness, flux_smoothness, abrupt_ratio):
    s1 = np.exp(-centroid_std / 900.0)
    s2 = np.exp(-flux_std / 0.6)
    s3 = np.exp(-centroid_smoothness / 600.0)
    s4 = np.exp(-flux_smoothness / 0.4)
    s5 = np.exp(-5.0 * abrupt_ratio)
    return float(0.2 * s1 + 0.2 * s2 + 0.2 * s3 + 0.2 * s4 + 0.2 * s5)


class AudioStabilityAnalyzer:
    def __init__(self):
        print("Loading speaker verification model (Resemblyzer)...")
        self.encoder = VoiceEncoder()
        print("Model loaded.")

    def extract_audio(self, mp4_path, sr=16000):
        cmd = [
            "ffmpeg", "-i", mp4_path,
            "-vn", "-ac", "1", "-ar", str(sr),
            "-f", "s16le", "-acodec", "pcm_s16le",
            "pipe:1",
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        if not result.stdout:
            raise ValueError("Video contains no audio track")
        audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        return audio, sr

    def analyze_speaker_stability(self, y, sr, window_size=1.0, step_size=0.5):
        wav = preprocess_wav(y, source_sr=sr)
        embeddings = []

        step = int(step_size * 16000)
        win = int(window_size * 16000)

        for i in range(0, len(wav) - win + 1, step):
            seg = wav[i : i + win]
            if np.abs(seg).mean() > 0.001:
                emb = self.encoder.embed_utterance(seg)
                embeddings.append(emb)

        if not embeddings:
            raise ValueError("No active vocal segments extracted")

        embeddings_array = np.array(embeddings)
        anchor = np.mean(embeddings_array, axis=0)
        target_embs = embeddings[1:] if len(embeddings) > 1 else embeddings
        sims = np.array([1 - cosine(anchor, e) for e in target_embs])

        avg_sim = float(np.mean(sims))
        min_sim = float(np.min(sims))

        if len(sims) > 1:
            sims_diff = np.diff(sims)
            smoothness = float(np.std(sims_diff))
            threshold = 1.5 * np.std(sims_diff)
            abrupt_changes = np.sum(np.abs(sims_diff) > threshold)
            abrupt_ratio = float(abrupt_changes / len(sims_diff))
        else:
            smoothness = 0.0
            abrupt_ratio = 0.0

        return {
            "avg_sim": avg_sim,
            "min_sim": min_sim,
            "smoothness": smoothness,
            "abrupt_ratio": abrupt_ratio,
        }

    def analyze_energy_stability(self, y, sr):
        rms = librosa.feature.rms(y=y)[0]

        rms_mean = np.mean(rms)
        rms_std_raw = np.std(rms)
        rms_cv = rms_std_raw / (rms_mean + 1e-6)

        rms_norm = (rms - rms.min()) / (rms.max() - rms.min() + 1e-6)

        rms_diff = np.diff(rms_norm)
        smoothness = float(np.std(rms_diff)) if len(rms_diff) > 0 else 0.0

        if len(rms_diff) > 0:
            threshold = 1.5 * np.std(rms_diff)
            abrupt_changes = np.sum(np.abs(rms_diff) > threshold)
            abrupt_ratio = float(abrupt_changes / len(rms_diff))
        else:
            abrupt_ratio = 0.0

        return {
            "rms_cv": float(rms_cv),
            "rms_std": float(np.std(rms_norm)),
            "smoothness": smoothness,
            "abrupt_ratio": abrupt_ratio,
        }

    def analyze_loudness_stability(self, y, sr):
        audio = y
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        meter = pyln.Meter(sr)
        win = int(3.0 * sr)
        hop = int(1.0 * sr)

        lufs = []
        for i in range(0, len(audio) - win + 1, hop):
            lufs.append(meter.integrated_loudness(audio[i : i + win]))

        if len(lufs) < 2:
            raise ValueError("Audio too short for loudness window statistics")

        lufs_array = np.array(lufs)
        lufs_array = lufs_array[np.isfinite(lufs_array)]

        if len(lufs_array) < 2:
            raise ValueError("Insufficient finite LUFS windows (mostly silent)")

        lufs_std = float(np.std(lufs_array))
        lufs_range = float(np.max(lufs_array) - np.min(lufs_array))

        lufs_diff = np.diff(lufs_array)
        smoothness = float(np.std(lufs_diff))

        threshold = 1.5 * np.std(lufs_diff)
        abrupt_changes = np.sum(np.abs(lufs_diff) > threshold)
        abrupt_ratio = float(abrupt_changes / len(lufs_diff)) if len(lufs_diff) > 0 else 0.0

        return {
            "lufs_std": lufs_std,
            "lufs_range": lufs_range,
            "smoothness": smoothness,
            "abrupt_ratio": abrupt_ratio,
        }

    def analyze_spectral_stability(self, y, sr):
        S = np.abs(librosa.stft(y))
        centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        flux = librosa.onset.onset_strength(S=S, sr=sr)

        centroid_std = float(np.std(centroid))
        flux_std = float(np.std(flux))

        centroid_diff = np.diff(centroid)
        centroid_smoothness = float(np.std(centroid_diff)) if len(centroid_diff) > 0 else 0.0

        flux_diff = np.diff(flux)
        flux_smoothness = float(np.std(flux_diff)) if len(flux_diff) > 0 else 0.0

        if len(centroid_diff) > 0 and len(flux_diff) > 0:
            centroid_threshold = 1.5 * np.std(centroid_diff)
            flux_threshold = 1.5 * np.std(flux_diff)
            centroid_abrupt = np.sum(np.abs(centroid_diff) > centroid_threshold)
            flux_abrupt = np.sum(np.abs(flux_diff) > flux_threshold)
            abrupt_ratio = float(
                (centroid_abrupt / len(centroid_diff) + flux_abrupt / len(flux_diff)) / 2.0
            )
        else:
            abrupt_ratio = 0.0

        return {
            "centroid_std": centroid_std,
            "flux_std": flux_std,
            "centroid_smoothness": centroid_smoothness,
            "flux_smoothness": flux_smoothness,
            "abrupt_ratio": abrupt_ratio,
        }

    def run_analysis_one_video(self, mp4_path):
        y, sr = self.extract_audio(mp4_path)

        spk_s = None
        speaker_metrics = None
        try:
            speaker_metrics = self.analyze_speaker_stability(y, sr)
            spk_s = float(
                speaker_score(
                    speaker_metrics["avg_sim"],
                    speaker_metrics["min_sim"],
                    speaker_metrics["smoothness"],
                    speaker_metrics["abrupt_ratio"],
                )
            )
        except Exception:
            pass

        en_s = None
        energy_metrics = None
        try:
            energy_metrics = self.analyze_energy_stability(y, sr)
            en_s = float(
                energy_score(
                    energy_metrics["rms_cv"],
                    energy_metrics["smoothness"],
                    energy_metrics["abrupt_ratio"],
                )
            )
        except Exception:
            pass

        loud_s = None
        loud_metrics = None
        try:
            loud_metrics = self.analyze_loudness_stability(y, sr)
            loud_s = float(
                loudness_score(
                    loud_metrics["lufs_std"],
                    loud_metrics["lufs_range"],
                    loud_metrics["smoothness"],
                    loud_metrics["abrupt_ratio"],
                )
            )
        except Exception:
            pass

        spec_s = None
        spec_metrics = None
        try:
            spec_metrics = self.analyze_spectral_stability(y, sr)
            spec_s = float(
                spectral_score(
                    spec_metrics["centroid_std"],
                    spec_metrics["flux_std"],
                    spec_metrics["centroid_smoothness"],
                    spec_metrics["flux_smoothness"],
                    spec_metrics["abrupt_ratio"],
                )
            )
        except Exception:
            pass

        valid_dims = []
        for w, s in [(0.35, spk_s), (0.15, en_s), (0.10, loud_s), (0.40, spec_s)]:
            if s is not None and np.isfinite(s):
                valid_dims.append((w, s))

        if not valid_dims:
            raise ValueError("All four audio stability sub-dimensions failed")

        total_w = sum(w for w, _ in valid_dims)
        final_score = float(sum(w * s for w, s in valid_dims) / total_w)

        def _dim_dict(metrics, score, keys):
            if metrics is None:
                d = {k: None for k in keys}
                d["score"] = None
                return d
            d = {k: metrics[k] for k in keys}
            d["score"] = score
            return d

        return {
            "video": mp4_path,
            "metrics": {
                "speaker": _dim_dict(
                    speaker_metrics,
                    spk_s,
                    ["avg_sim", "min_sim", "smoothness", "abrupt_ratio"],
                ),
                "energy": _dim_dict(
                    energy_metrics,
                    en_s,
                    ["rms_cv", "rms_std", "smoothness", "abrupt_ratio"],
                ),
                "loudness": _dim_dict(
                    loud_metrics,
                    loud_s,
                    ["lufs_std", "lufs_range", "smoothness", "abrupt_ratio"],
                ),
                "spectral": _dim_dict(
                    spec_metrics,
                    spec_s,
                    [
                        "centroid_std",
                        "flux_std",
                        "centroid_smoothness",
                        "flux_smoothness",
                        "abrupt_ratio",
                    ],
                ),
            },
            "final_stability_score": final_score,
        }


def parse_args():
    p = argparse.ArgumentParser(description="Audio Stability Evaluation v2")
    _have_root = Path(__file__).resolve().parents[2]
    p.add_argument(
        "--txt_dir",
        type=str,
        default=str(_have_root / "Path" / "Video_Path" / "Stability"),
    )
    p.add_argument("--out_dir", type=str, default="Score_v2")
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

    analyzer = AudioStabilityAnalyzer()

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

        header = [
            "video",
            "final_score",
            "spk_avg_sim",
            "spk_min_sim",
            "spk_score",
            "energy_rms_std",
            "energy_score",
            "loud_lufs_std",
            "loud_lufs_range",
            "loud_score",
            "spec_centroid_std",
            "spec_flux_std",
            "spec_score",
            "video_path",
        ]
        lines = [",".join(header)]
        final_scores = []

        for vp in videos:
            stem = vp.stem
            try:
                res = analyzer.run_analysis_one_video(str(vp))
                m = res["metrics"]
                final = float(res["final_stability_score"])

                if np.isfinite(final):
                    final_scores.append(final)

                def _fmt(v):
                    return f"{v:.6f}" if v is not None else "N/A"

                row = [
                    stem,
                    f"{final:.6f}",
                    _fmt(m["speaker"].get("avg_sim")),
                    _fmt(m["speaker"].get("min_sim")),
                    _fmt(m["speaker"].get("score")),
                    _fmt(m["energy"].get("rms_std")),
                    _fmt(m["energy"].get("score")),
                    _fmt(m["loudness"].get("lufs_std")),
                    _fmt(m["loudness"].get("lufs_range")),
                    _fmt(m["loudness"].get("score")),
                    _fmt(m["spectral"].get("centroid_std")),
                    _fmt(m["spectral"].get("flux_std")),
                    _fmt(m["spectral"].get("score")),
                    str(vp),
                ]
                lines.append(",".join(row))
                print(f"[OK] {stem}: {final:.3f}")

            except Exception as e:
                reason = str(e).replace(",", ";")
                row = [stem] + ["ERROR"] * (len(header) - 2) + [f"{str(vp)} ERROR: {reason}"]
                lines.append(",".join(row))
                print(f"[ERROR] {stem}: {e}")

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
