# calc_multi_shot_consistency.py
# ---------------------------------------------------------------------
# Core Processing Logic (Multi-Shot Consistency):
# Evaluates spatiotemporal coherence and semantic consistency between adjacent shots in videos.
#
# 1. Shot Parsing:
#    Does not perform segmentation here, instead reads pre-computed shot.txt to obtain continuous shot time segments for each video.
#
# 2. Visual Similarity (Visual Modality - sim_viclip):
#    Uses “global+local” weighted fusion strategy. To address contradiction between 3D model receptive field limitations
#    and variable long shot durations, specially designed feature integration logic based on Temporal Pooling:
#    - Global (sim_v_avg):
#      * Sampling operation: uniformly extract N time points within each shot (default 4). At each time point, capture
#        a small segment to feed into ViCLIP, whose underlying model forcibly aligns/downsamples to fixed input frames (T=8 frames).
#      * Design rationale: Single input of 8 frames can only cover ~1-2 seconds of local micro-actions, cannot represent
#        entire variable-length shot. By uniformly sampling 4 times within 1 shot (actually extracting 32 frames total),
#        and averaging these 4 feature vectors in Latent Space, can effectively fuse macro-semantics from beginning,
#        middle, and end of the shot, making it more robust to local motion blur or brief occlusions.
#      * Calculation logic: compute cosine similarity between global average feature vectors of adjacent two shots.
#    - Local (sim_v_edge):
#      At adjacent boundary (tail of left shot, head of right shot), take specified length segments each (default 1 second,
#      also limited by 8-frame mechanism), specifically for computing smoothness at boundary transitions.
#    - Fusion score: sim_viclip = (1 - edge_weight) * sim_v_avg + edge_weight * sim_v_edge (edge_weight default 0.2)
#
# 3. Audio Similarity (Audio Modality - sim_audio):
#    To extract stable and representative acoustic features, avoiding information loss from truncation, audio processing
#    based on entire shot's complete duration:
#    - Voice coherence (sim_spk):
#      * Extract audio features for entire shot, extract Speaker Embedding via voice model and compute cosine similarity
#        between adjacent shots.
#      * Purpose: specifically track absolute consistency of protagonist “speaker identity/timbre” in continuous shots.
#    - Semantic coherence (sim_sem):
#      * Extract semantic Audio Embedding for entire shot via CLAP model and compute cosine similarity.
#      * Purpose: specifically evaluate coherence of background ambient sound, BGM, or overall acoustic scene.
#    - ASC scene perception and dynamic fusion (Dynamic Fusion):
#      * Introduce AudioSet Scene Classifier (ASC) to perform acoustic scene 3-way classification on adjacent two shots
#        (Speech / Music / Environment).
#      * Dynamically allocate voice weight (w_spk) and semantic weight (w_sem) via preset Look-up Table based on classification results.
#      * Design rationale and typical scenarios:
#        > Pure speech (Speech + Speech): w_spk=0.8, w_sem=0.2. Extremely focus on whether voice breaks character, ensuring same person speaking.
#        > Pure music/environment (Music + Music): w_spk=0.15, w_sem=0.85. Focus on whether background BGM or ambient sound is coherent, downplay voice.
#        > Cross-scene (e.g. Speech + Music): w_spk=0.4, w_sem=0.6. When scene transitions occur (speech to music), semantic coherence
#          (0.6) slightly dominates to evaluate whether background atmosphere transition is natural; simultaneously retain moderate
#          voice weight (0.4) as soft error tolerance to prevent extremely abrupt timbre breaks during video transitions (e.g. deep male
#          voice suddenly changes to sharp noise).
#      * Calculation logic: sim_audio = w_spk * sim_spk + w_sem * sim_sem
#    - Silence and low-energy error tolerance mechanism (Silence/Low-Energy Handling):
#      * Global level: if entire video's audio RMS < 0.005 (controlled by audio_skip_when_silent), globally disable audio evaluation,
#        set audio weight to 0.
#      * Local level: when evaluating adjacent shot pair, if RMS of either segment < 0.01:
#        > Default behavior (audio_skip_when_low_energy=True): directly set current pair's audio weight (audio_weight) to 0, skip audio scoring.
#        > Weight reduction behavior (when set to False): significantly reduce audio weight proportionally (default multiply 0.3), but retain
#          extremely small minimum fallback weight (default 0.1) to avoid completely discarding weak audio information.
#      * Design rationale: Features extracted from silence or extremely low energy segments are often irregular noise floor, forcibly
#        calculating similarity of noise floor causes scoring collapse, leading to unfair penalties.
#
# 4. Cross-modal fusion (Score):
#    Base formula: score = alpha * sim_viclip + (1 - alpha) * sim_audio (alpha default 0.8)
#    Dynamic fallback (Dynamic Fallback):
#    - When audio modality is valid, vision accounts for 80%, audio 20%.
#    - When above “silence error tolerance mechanism” is triggered causing audio weight (audio_weight) to be set to 0, system
#      automatically triggers fallback, formula becomes score = 1.0 * sim_viclip. I.e. for segments without valid audio support,
#      100% rely on visual coherence for evaluation, avoiding total score being unexpectedly dragged down.
#
# 5. Video-level aggregation (Aggregation):
#    Perform weighted average (Duration-weighted Averaging) on all shot pair results for entire video.
#    - Core calculation formula: final_S = Σ (score_i * w_i) / Σ w_i
#      * where score_i is cross-modal fusion score for i-th adjacent shot pair.
#      * Weight w_i = min(lenA, lenB), i.e. “shortest duration” of adjacent two shots.
#    - Weight design rationale: prevent “flickering shots” from polluting total score. E.g. a 5-second normal shot connecting to
#      a 0.2-second extremely short chaotic shot, this transition's weight w_i will be strictly limited to 0.2, avoiding individual
#      abnormally short shots dominating overall scoring.
#    - Anomaly cleanup and fallback (Robustness Pipeline):
#      * Short shot merging: before evaluation, fragmented shots shorter than min_shot_sec (default 1 second) are forcibly merged
#        into adjacent shots.
#      * One-shot fallback (Fixed Window Fallback): if video itself has no detected transitions (Shot < 2), or after merging fewer than 2,
#        system will forcibly cut by fixed window (default 4 seconds) to ensure final output of coherence evaluation metrics.
#    - Fine-grained metric output:
#      In addition to final fusion total score final_S, above weighted aggregation formula also applies to pure visual (final_V),
#      pure audio (final_A), and audio decomposition terms: voice (final_A_spk) and semantic (final_A_sem), facilitating
#      multi-dimensional ablation analysis.
# ---------------------------------------------------------------------
# Code description:
#
# Input:
#   - --video_dir: Folder containing videos to be evaluated
#   - --shot_txt: Text file containing shot timestamps for each video (relative paths based on this script directory)
#
# Processing flow:
#   Process video list one by one -> extract entire audio and reuse -> compare each adjacent shot pair to compute V/A scores -> weighted aggregation
#
# Output:
#   - score.txt in JSON/TXT format, containing detailed metrics:
#     video, final_S, final_V, final_A, final_A_spk, final_A_sem, duration, num_shots, num_pairs, video_path
#     as well as average aggregated statistics across all videos.
#
# Dependencies:
#   - pip install numpy torch torchaudio opencv-python laion_clap tqdm
#   - System requires ffmpeg installation
#
# Notes (legacy explanations):
#   - “Proportionally scaled adaptive window” logic has been deprecated, currently using more stable fixed clip limits (video_clip_sec/audio_clip_sec).
#   - ViCLIP open-source implementations have large interface differences, this project loads and adapts via HAVE.download_load_model.
# ---------------------------------------------------------------------

import os
import re
import sys
import json
import subprocess
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from get_label import predict_label
import numpy as np
import cv2
import torch
import torchaudio
from tqdm import tqdm


# =============================
# Utils
# =============================
def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a = l2_normalize(a)
    b = l2_normalize(b)
    return float((a * b).sum(dim=-1).clamp(-1, 1).item())


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def video_stem(video_path: str) -> str:
    base = os.path.basename(video_path)
    stem, _ = os.path.splitext(base)
    return stem


def extract_audio_to_tensor(video_path: str, sr: int = 48000) -> torch.Tensor:
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "pipe:1"
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    audio_np = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return torch.from_numpy(audio_np).unsqueeze(0)  # [1, T]


def get_video_meta(video_path: str) -> Tuple[float, int, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 1e-6 or n_frames <= 0:
        raise RuntimeError("Invalid video meta")
    return fps, n_frames, n_frames / fps




def slice_audio_segment(waveform: torch.Tensor, t0: float, t1: float, target_sr: int = 48000) -> torch.Tensor:
    T = waveform.shape[-1]
    start = int(max(0.0, t0) * target_sr)
    end = int(max(0.0, t1) * target_sr)
    start = max(0, min(T, start))
    end = max(0, min(T, end))
    if end <= start:
        end = min(T, start + 1)
    return waveform[:, start:end]


def audio_rms(x: torch.Tensor, eps: float = 1e-8) -> float:
    return float(torch.sqrt(torch.mean(x.float() ** 2) + eps).item())


def list_videos(video_dir: Path, exts: List[str]) -> List[Path]:
    exts_l = set(e.lower() for e in exts)
    if not video_dir.exists():
        return []
    return [p for p in sorted(video_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts_l]


def int16_to_float32(x: np.ndarray) -> np.ndarray:
    return (x / 32767.0).astype(np.float32)


def float32_to_int16(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, a_min=-1.0, a_max=1.0)
    return (x * 32767.0).astype(np.int16)


# =============================
# Shot txt parsing
# =============================
def _parse_scenes_str(s: str) -> List[Tuple[float, float]]:
    if s is None:
        return []
    s = str(s).strip()
    if not s:
        return []
    pairs = re.findall(r"\[\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\]", s)
    out = []
    for a, b in pairs:
        a = float(a)
        b = float(b)
        if b > a:
            out.append((a, b))
    out.sort(key=lambda x: x[0])

    fixed = []
    for a, b in out:
        if not fixed:
            fixed.append((a, b))
        else:
            pa, _ = fixed[-1]
            if a < pa:
                a = pa
            if b <= a:
                continue
            fixed.append((a, b))
    return fixed


def load_shots_from_shot_txt(shot_txt: str) -> Dict[str, Dict]:
    shot_map: Dict[str, Dict] = {}
    p = Path(shot_txt)
    if not p.exists():
        return shot_map

    lines = p.read_text(encoding="utf-8").splitlines()
    lines = [ln.strip() for ln in lines if ln.strip()]
    if not lines:
        return shot_map

    start_idx = 0
    if "video" in lines[0] and "scenes" in lines[0] and "video_path" in lines[0]:
        start_idx = 1

    for ln in lines[start_idx:]:
        m = re.match(r'^\s*([^,]+)\s*,\s*"(.*)"\s*,\s*(.+?)\s*$', ln)
        if m:
            video = m.group(1).strip()
            scenes = m.group(2).strip()
            video_path = m.group(3).strip()
        else:
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) < 3:
                continue
            video = parts[0]
            video_path = parts[-1]
            scenes = ",".join(parts[1:-1]).strip().strip('"')

        shots = _parse_scenes_str(scenes)
        shot_map[video] = {"video": video, "video_path": video_path, "shots": shots}

    return shot_map


def resolve_video_key(video_path: str) -> str:
    return Path(video_path).name


# =============================
# Speaker embedding 
# =============================
@dataclass
class SpeakerConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class SpeakerEmbedder:
    def __init__(self, cfg: SpeakerConfig):
        self.cfg = cfg
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from download_load_model import load_speaker_from_dir
        self.model = load_speaker_from_dir()
        self.model.eval()
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.cfg.device)
        self.spk_sr = 16000

    @torch.no_grad()
    def embed_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            x = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            x = waveform.mean(dim=0, keepdim=True) if waveform.shape[0] > 1 else waveform
        else:
            raise ValueError(f"Unexpected waveform shape: {tuple(waveform.shape)}")

        x = x.to(self.cfg.device)

        if hasattr(self.model, "encode_batch"):
            emb = self.model.encode_batch(x)
        elif callable(self.model):
            emb = self.model(x)
        else:
            raise RuntimeError("Unsupported speaker model interface")

        if isinstance(emb, (list, tuple)):
            emb = emb[0]
        emb = emb.to(self.cfg.device)
        return l2_normalize(emb)[0]

    @torch.no_grad()
    def score_pair(self, wav_a: torch.Tensor, wav_b: torch.Tensor, sr: int) -> float:
        if wav_a.dim() == 1:
            wav_a = wav_a.unsqueeze(0)
        if wav_b.dim() == 1:
            wav_b = wav_b.unsqueeze(0)
        if sr != self.spk_sr:
            wav_a = torchaudio.functional.resample(wav_a, sr, self.spk_sr)
            wav_b = torchaudio.functional.resample(wav_b, sr, self.spk_sr)
        wav_a = wav_a.to(self.cfg.device)
        wav_b = wav_b.to(self.cfg.device)
        if hasattr(self.model, "verify_batch"):
            try:
                score, _ = self.model.verify_batch(wav_a, wav_b)
                if torch.is_tensor(score):
                    return float(score.squeeze().detach().cpu().item())
            except Exception:
                pass
        if hasattr(self.model, "encode_batch"):
            emb_a = self.model.encode_batch(wav_a)
            emb_b = self.model.encode_batch(wav_b)
        elif callable(self.model):
            emb_a = self.model(wav_a)
            emb_b = self.model(wav_b)
        else:
            raise RuntimeError("Unsupported speaker model interface")
        if isinstance(emb_a, (list, tuple)):
            emb_a = emb_a[0]
        if isinstance(emb_b, (list, tuple)):
            emb_b = emb_b[0]
        emb_a = l2_normalize(emb_a)[0].detach().cpu()
        emb_b = l2_normalize(emb_b)[0].detach().cpu()
        return cosine_sim(emb_a, emb_b)


# =============================
# CLAP semantic audio embedding
# =============================
@dataclass
class ClapConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    quantize_audio: bool = True


class ClapEmbedder:
    def __init__(self, cfg: ClapConfig):
        self.cfg = cfg
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from download_load_model import load_laion_clap_from_dir
        self.model = load_laion_clap_from_dir()
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.cfg.device).eval()

    @torch.no_grad()
    def embed_audio_np(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        m = self.model.to(self.cfg.device).eval() if hasattr(self.model, "to") else self.model
        audio_data = audio.astype(np.float32).reshape(1, -1)

        if hasattr(m, "get_audio_embedding_from_data"):
            if self.cfg.quantize_audio:
                audio_q = int16_to_float32(float32_to_int16(audio_data))
                audio_tensor = torch.from_numpy(audio_q).float().to(self.cfg.device)
            else:
                audio_tensor = torch.from_numpy(audio_data).float().to(self.cfg.device)

            a = m.get_audio_embedding_from_data(x=audio_tensor, use_tensor=True)
            if not torch.is_tensor(a):
                a = torch.tensor(a)
            a = a.to(self.cfg.device)
            if a.ndim == 2:
                a = a[0]
            return l2_normalize(a)

        wav = torch.from_numpy(audio_data).float().to(self.cfg.device)
        if hasattr(m, "get_audio_features"):
            try:
                a = m.get_audio_features(wav, sr=sr)
            except TypeError:
                a = m.get_audio_features(wav)
            if not torch.is_tensor(a):
                a = torch.tensor(a)
            a = a.to(self.cfg.device)
            if a.ndim == 2:
                a = a[0]
            return l2_normalize(a)

        if hasattr(m, "encode_audio"):
            try:
                a = m.encode_audio(wav, sr=sr)
            except TypeError:
                a = m.encode_audio(wav)
            if not torch.is_tensor(a):
                a = torch.tensor(a)
            a = a.to(self.cfg.device)
            if a.ndim == 2:
                a = a[0]
            return l2_normalize(a)

        raise RuntimeError("CLAP model lacks audio encoding interface.")


# =============================
# ASC (AudioSet) scene classifier
# =============================
@dataclass
class AscConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    asc_sr: int = 16000
    clip_seconds: float = 10.0
    rules_path: str = "audioset_3class_rules.json"


class AscClassifier:
    def __init__(self, cfg: AscConfig):
        self.cfg = cfg
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from download_load_model import load_hst_audioset_from_dir
        self.model, self.idx2label = load_hst_audioset_from_dir()
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.cfg.device).eval()

        # scence_dir = Path(__file__).resolve().parents[2] / "semantic_consistency" / "scence_consistency"
        # sys.path.insert(0, str(scence_dir))
        from get_label import predict_label  # noqa: E402
        self.predict_label = predict_label

        self.rules = load_asc_rules(self.cfg.rules_path, base_dir=Path(__file__).resolve().parent)

    def classify(self, waveform: torch.Tensor, audio_sr: int) -> Dict[str, Optional[str]]:
        if waveform.dim() == 2:
            wav = waveform.mean(dim=0)
        else:
            wav = waveform
        wav_np = wav.detach().cpu().numpy().astype(np.float32)

        best_label, best_score, best_class_id = self.predict_label(
            model=self.model,
            audio=wav_np,
            idx2label=self.idx2label,
            sample_rate=self.cfg.asc_sr,
            audio_sr=audio_sr,
            clip_seconds=self.cfg.clip_seconds,
            device=torch.device(self.cfg.device),
        )
        mapped = map_label_to_class(best_label, self.rules)
        return {
            "label": best_label,
            "score": float(best_score),
            "class_id": int(best_class_id),
            "class_3": mapped,
        }


# =============================
# ViCLIP
# =============================
class ViCLIPWrapper(torch.nn.Module):
    def __init__(self, clip, tokenizer, device: str):
        super().__init__()
        self.clip = clip
        self.tokenizer = tokenizer
        self.device = device
        self.v_mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
        self.v_std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)

    def _normalize_np(self, data: np.ndarray) -> np.ndarray:
        return (data / 255.0 - self.v_mean) / self.v_std

    def frames2tensor(self, frames_rgb: List[np.ndarray], target_size=(224, 224)) -> torch.Tensor:
        T = 8
        n = len(frames_rgb)
        if n <= 0:
            raise ValueError("Empty frames_rgb")

        if n == T:
            sel = list(range(n))
        elif n < T:
            sel = list(range(n)) + [n - 1] * (T - n)
        else:
            sel = np.linspace(0, n - 1, T).astype(int).tolist()

        frames_rgb = [frames_rgb[i] for i in sel]
        frames_rgb = [cv2.resize(x, target_size) for x in frames_rgb]
        tube = [np.expand_dims(self._normalize_np(x), axis=(0, 1)) for x in frames_rgb]
        tube = np.concatenate(tube, axis=1)
        tube = np.transpose(tube, (0, 1, 4, 2, 3))
        return torch.from_numpy(tube).to(self.device, non_blocking=True).float()

    @torch.no_grad()
    def encode_video(self, clips: List[List[np.ndarray]]) -> torch.Tensor:
        self.clip = self.clip.to(self.device).eval()
        out = []
        for frames_rgb in clips:
            if not frames_rgb:
                continue
            vid_tensor = self.frames2tensor(frames_rgb)
            vf = self.clip.get_vid_features(vid_tensor)
            out.append(vf)
        if not out:
            return torch.empty((0, 1))
        feats = torch.cat(out, dim=0)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.detach().cpu()


@dataclass
class ViCLIPConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    sample_fps: float = 8.0
    max_read_frames: int = 64


class ViCLIPEncoder:
    def __init__(self, cfg: ViCLIPConfig):
        self.cfg = cfg
        self.device = cfg.device
        self.wrapper = self._load_model()

    def _load_model(self) -> ViCLIPWrapper:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from download_load_model import load_viclip_from_dir
        clip, tokenizer = load_viclip_from_dir()
        wrapper = ViCLIPWrapper(clip=clip, tokenizer=tokenizer, device=self.device)
        wrapper.eval()
        return wrapper

    def _read_frames_in_time_range(self, video_path: str, t0: float, t1: float) -> List[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 1e-6 or n_frames <= 0:
            cap.release()
            raise RuntimeError("Invalid video meta")

        t0 = max(0.0, t0)
        t1 = max(t0, t1)

        start_f = int(round(t0 * fps))
        end_f = int(round(t1 * fps))
        start_f = max(0, min(n_frames - 1, start_f))
        end_f = max(0, min(n_frames, end_f))
        if end_f <= start_f:
            end_f = min(n_frames, start_f + 1)

        dur = (end_f - start_f) / fps
        target_n = int(max(1, round(dur * self.cfg.sample_fps)))
        target_n = min(target_n, self.cfg.max_read_frames)

        if target_n <= 1:
            indices = [start_f]
        else:
            indices = np.linspace(start_f, end_f - 1, target_n).astype(int).tolist()

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(rgb)

        cap.release()
        return frames

    @torch.no_grad()
    def embed_video_clip(self, video_path: str, t0: float, t1: float) -> torch.Tensor:
        frames = self._read_frames_in_time_range(video_path, t0, t1)
        if not frames:
            raise RuntimeError(f"Failed to read frames for clip: {video_path} [{t0},{t1}]")
        feats = self.wrapper.encode_video([frames])
        if feats.numel() == 0:
            raise RuntimeError("ViCLIP returned empty features")
        emb = feats[0].to(self.device)
        return l2_normalize(emb)


# =============================
# Pairwise adjacent-shot edge similarity
# =============================
@dataclass
class PairEdgeWindowConfig:
    video_ratio: float = 0.25
    audio_ratio: float = 0.35
    video_wmin: float = 1.0
    video_wmax: float = 6.0
    audio_wmin: float = 1.5
    audio_wmax: float = 8.0
    video_clip_sec: float = 1.0
    audio_clip_sec: float = 2.0


@dataclass
class ScoreConfig:
    alpha: float = 0.8
    audio_sr: int = 48000
    num_windows: int = 3
    audio_energy_threshold: float = 0.01
    audio_energy_threshold_global: float = 0.005
    audio_low_energy_scale: float = 0.3
    audio_weight_floor: float = 0.1
    audio_skip_when_low_energy: bool = True
    audio_skip_when_silent: bool = True
    win: PairEdgeWindowConfig = PairEdgeWindowConfig()
    video_shot_samples: int = 4
    video_edge_weight: float = 0.2
    enable_clap_semantic: bool = True
    enable_asc_weighting: bool = True
    asc: AscConfig = AscConfig()
    clap: ClapConfig = ClapConfig()


DEFAULT_AUDIO_WEIGHT_TABLE = {
    "speech": {"speech": (0.8, 0.2), "music": (0.4, 0.6), "environment": (0.4, 0.6), "unknown": (0.6, 0.4)},
    "music": {"music": (0.15, 0.85), "environment": (0.2, 0.8), "speech": (0.4, 0.6), "unknown": (0.3, 0.7)},
    "environment": {"environment": (0.25, 0.75), "speech": (0.4, 0.6), "music": (0.2, 0.8), "unknown": (0.4, 0.6)},
    "unknown": {"unknown": (0.5, 0.5), "speech": (0.6, 0.4), "music": (0.3, 0.7), "environment": (0.4, 0.6)},
}


def load_asc_rules(path: str, base_dir: Optional[Path] = None) -> Dict:
    p = Path(path)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    if not p.exists():
        raise RuntimeError(f"ASC rules file not found: {str(p)}")
    obj = json.loads(p.read_text(encoding="utf-8"))
    return obj


def map_label_to_class(label: str, rules: Dict) -> str:
    if not label:
        return rules.get("default_class", "environment")
    label_l = label.strip().lower()

    overrides = rules.get("overrides", {})
    for k, v in overrides.items():
        if label_l == str(k).strip().lower():
            return str(v)

    kw_rules = rules.get("keyword_rules", {})
    for cls_name, kws in kw_rules.items():
        for kw in kws:
            if str(kw).lower() in label_l:
                return str(cls_name)

    return rules.get("default_class", "environment")


def get_pair_audio_weights(cls_a: Optional[str], cls_b: Optional[str]) -> Tuple[float, float]:
    ca = (cls_a or "unknown").lower()
    cb = (cls_b or "unknown").lower()
    if ca not in DEFAULT_AUDIO_WEIGHT_TABLE:
        ca = "unknown"
    if cb not in DEFAULT_AUDIO_WEIGHT_TABLE:
        cb = "unknown"
    if cb in DEFAULT_AUDIO_WEIGHT_TABLE[ca]:
        return DEFAULT_AUDIO_WEIGHT_TABLE[ca][cb]
    if ca in DEFAULT_AUDIO_WEIGHT_TABLE.get(cb, {}):
        return DEFAULT_AUDIO_WEIGHT_TABLE[cb][ca]
    return (0.5, 0.5)


def _sample_shot_starts(s: float, e: float, clip_len: float, k: int) -> List[float]:
    span = (e - s) - clip_len
    if clip_len <= 1e-6:
        return []
    if span <= 1e-6 or k <= 1:
        return [s + max(0.0, span) * 0.5]
    return np.linspace(s, s + span, k).astype(float).tolist()


def _embed_shot_avg(
    viclip: ViCLIPEncoder,
    video_path: str,
    s: float,
    e: float,
    clip_len: float,
    k: int,
) -> Optional[torch.Tensor]:
    starts = _sample_shot_starts(s, e, clip_len, k)
    if not starts:
        return None
    embs = []
    for st in starts:
        emb = viclip.embed_video_clip(video_path, st, st + clip_len)
        embs.append(emb)
    if not embs:
        return None
    emb = torch.stack(embs, dim=0).mean(dim=0)
    return l2_normalize(emb)


def compute_adjacent_shot_pair_scores(
    video_path: str,
    shots_sec: List[Tuple[float, float]],
    duration: float,
    viclip: ViCLIPEncoder,
    speaker: SpeakerEmbedder,
    clap: Optional[ClapEmbedder],
    asc: Optional[AscClassifier],
    wav_full: torch.Tensor,
    cfg: ScoreConfig,
    audio_disabled: bool = False
) -> List[Dict]:
    out = []

    shot_audio = []
    for s, e in shots_sec:
        wav_seg = slice_audio_segment(wav_full, s, e, target_sr=cfg.audio_sr)
        rms = audio_rms(wav_seg)

        sem_emb = None
        asc_meta = None

        if not audio_disabled:
            if cfg.enable_clap_semantic and clap is not None:
                wav_np = wav_seg.detach().cpu().numpy().astype(np.float32)
                sem_emb = clap.embed_audio_np(wav_np, sr=cfg.audio_sr)
            if cfg.enable_asc_weighting and asc is not None:
                asc_meta = asc.classify(wav_seg, audio_sr=cfg.audio_sr)

        shot_audio.append({
            "rms": rms,
            "wav_seg": wav_seg,
            "sem_emb": sem_emb,
            "asc": asc_meta,
        })

    for i in range(len(shots_sec) - 1):
        sA, eA = shots_sec[i]
        sB, eB = shots_sec[i + 1]

        lenA = max(0.0, eA - sA)
        lenB = max(0.0, eB - sB)
        min_len = min(lenA, lenB)
        if min_len <= 1e-3:
            continue

        clip_len_avg = min(cfg.win.video_clip_sec, lenA, lenB)
        emb_Av_avg = _embed_shot_avg(viclip, video_path, sA, eA, clip_len_avg, cfg.video_shot_samples)
        emb_Bv_avg = _embed_shot_avg(viclip, video_path, sB, eB, clip_len_avg, cfg.video_shot_samples)
        sim_v_avg = None
        if emb_Av_avg is not None and emb_Bv_avg is not None:
            sim_v_avg = cosine_sim(emb_Av_avg, emb_Bv_avg)

        clip_len_edge = min(cfg.win.video_clip_sec, lenA, lenB)
        sim_v_edge = None
        if clip_len_edge > 1e-6:
            A_e0, A_e1 = clamp(eA - clip_len_edge, 0.0, duration), clamp(eA, 0.0, duration)
            B_e0, B_e1 = clamp(sB, 0.0, duration), clamp(sB + clip_len_edge, 0.0, duration)
            emb_Ae = viclip.embed_video_clip(video_path, A_e0, A_e1)
            emb_Be = viclip.embed_video_clip(video_path, B_e0, B_e1)
            sim_v_edge = cosine_sim(emb_Ae, emb_Be)

        w_edge = clamp(cfg.video_edge_weight, 0.0, 1.0)
        w_avg = 1.0 - w_edge
        if sim_v_avg is None and sim_v_edge is None:
            sim_v = 0.0
        elif sim_v_avg is None:
            sim_v = sim_v_edge
        elif sim_v_edge is None:
            sim_v = sim_v_avg
        else:
            sim_v = w_avg * sim_v_avg + w_edge * sim_v_edge

        sim_spk = None
        sim_sem = None
        sim_audio = None
        audio_weight = 1.0 - cfg.alpha
        rms_min = None
        w_spk, w_sem = 0.5, 0.5

        if not audio_disabled:
            feat_A = shot_audio[i]
            feat_B = shot_audio[i + 1]

            rms_min = min(feat_A["rms"], feat_B["rms"])

            if speaker is not None:
                sim_spk = speaker.score_pair(feat_A["wav_seg"], feat_B["wav_seg"], cfg.audio_sr)

            if feat_A["sem_emb"] is not None and feat_B["sem_emb"] is not None:
                sim_sem = cosine_sim(feat_A["sem_emb"], feat_B["sem_emb"])

            cls_a = feat_A["asc"]["class_3"] if feat_A["asc"] else "unknown"
            cls_b = feat_B["asc"]["class_3"] if feat_B["asc"] else "unknown"
            w_spk, w_sem = get_pair_audio_weights(cls_a, cls_b)

            if sim_spk is None and sim_sem is None:
                sim_audio = None
            elif sim_spk is None:
                w_spk, w_sem = 0.0, 1.0
                sim_audio = sim_sem
            elif sim_sem is None:
                w_spk, w_sem = 1.0, 0.0
                sim_audio = sim_spk
            else:
                sim_audio = w_spk * sim_spk + w_sem * sim_sem

            if rms_min is not None and rms_min < cfg.audio_energy_threshold:
                if cfg.audio_skip_when_low_energy:
                    audio_weight = 0.0
                    sim_audio = None
                else:
                    audio_weight = max(cfg.audio_weight_floor, audio_weight * cfg.audio_low_energy_scale)

        if sim_audio is None:
            audio_weight = 0.0

        score_raw = (1.0 - audio_weight) * sim_v + (audio_weight * sim_audio if sim_audio is not None else 0.0)
        score = max(0.0, min(1.0, (score_raw + 1.0) / 2.0))

        out.append({
            "pair_index": i,
            "shot_A": {"start": sA, "end": eA, "len": lenA},
            "shot_B": {"start": sB, "end": eB, "len": lenB},
            "boundary_time_sec": eA,
            "sim_viclip": sim_v,
            "sim_viclip_avg": sim_v_avg,
            "sim_viclip_edge": sim_v_edge,
            "video_edge_weight": w_edge,
            "video_shot_samples": int(cfg.video_shot_samples),
            "sim_spk": sim_spk,
            "sim_sem": sim_sem,
            "sim_audio": sim_audio,
            "score": score,
            "audio_weight": audio_weight,
            "audio_rms_min": rms_min,
            "audio_class_A": (shot_audio[i]["asc"]["class_3"] if shot_audio[i]["asc"] else None),
            "audio_class_B": (shot_audio[i + 1]["asc"]["class_3"] if shot_audio[i + 1]["asc"] else None),
            "audio_w_spk": (w_spk if not audio_disabled else None),
            "audio_w_sem": (w_sem if not audio_disabled else None),
            "weight_min_shot_len": min_len,
        })

    return out


def duration_weighted_avg(pairs: List[Dict], key: str, wkey: str = "weight_min_shot_len") -> Optional[float]:
    num = 0.0
    den = 0.0
    for r in pairs:
        if key not in r:
            continue
        v = r[key]
        if v is None:
            continue
        w = float(r.get(wkey, 0.0))
        if w <= 0:
            continue
        num += float(v) * w
        den += w
    return (num / den) if den > 0 else None


def build_fixed_windows(duration: float, win_sec: float) -> List[Tuple[float, float]]:
    if duration <= 0:
        return []
    win = max(0.1, float(win_sec))
    shots = []
    t = 0.0
    while t < duration - 1e-6:
        t1 = min(duration, t + win)
        if t1 > t + 1e-6:
            shots.append((t, t1))
        t = t1
    return shots


def merge_short_shots(shots_sec: List[Tuple[float, float]], min_shot_sec: float) -> List[Tuple[float, float]]:
    if not shots_sec:
        return []
    if min_shot_sec <= 0:
        return shots_sec
    merged: List[Tuple[float, float]] = []
    for s, e in shots_sec:
        if not merged:
            merged.append((s, e))
            continue
        dur = e - s
        if dur < min_shot_sec:
            prev_s, prev_e = merged[-1]
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    if len(merged) >= 2 and (merged[0][1] - merged[0][0]) < min_shot_sec:
        merged = [(merged[0][0], merged[1][1])] + merged[2:]
    return merged


# =============================
# Pipeline
# =============================
@dataclass
class PipelineConfig:
    shot_txt: str
    score: ScoreConfig = ScoreConfig()
    viclip: ViCLIPConfig = ViCLIPConfig()
    speaker: SpeakerConfig = SpeakerConfig()
    fallback_window_sec: float = 4.0
    min_shot_sec: float = 1.0


def run_one_video_scores_only(
    video_path: str,
    cfg: PipelineConfig,
    shot_map: Dict[str, Dict],
    viclip_encoder: Optional[ViCLIPEncoder] = None,
    speaker_model: Optional[SpeakerEmbedder] = None,
    clap_model: Optional[ClapEmbedder] = None,
    asc_model: Optional[AscClassifier] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], Dict]:
    _, _, duration = get_video_meta(video_path)

    key = resolve_video_key(video_path)
    shots_sec = shot_map.get(key, {}).get("shots", [])
    fallback_used = False
    if not shots_sec or len(shots_sec) < 2:
        shots_sec = build_fixed_windows(duration, cfg.fallback_window_sec)
        fallback_used = True

    shots_sec = [(clamp(s, 0.0, duration), clamp(e, 0.0, duration)) for s, e in shots_sec]
    shots_sec = [(s, e) for s, e in shots_sec if e > s + 1e-6]
    if not fallback_used:
        shots_sec = merge_short_shots(shots_sec, cfg.min_shot_sec)
        if len(shots_sec) < 2:
            shots_sec = build_fixed_windows(duration, cfg.fallback_window_sec)
            fallback_used = True
    if len(shots_sec) < 2:
        return None, None, None, None, None, {
            "reason": "insufficient_shots_after_fallback" if fallback_used else "invalid_shots_after_clamp",
            "video_path": video_path,
            "duration": duration
        }

    wav_full = extract_audio_to_tensor(video_path, sr=cfg.score.audio_sr)
    audio_disabled = False
    if cfg.score.audio_skip_when_silent:
        if audio_rms(wav_full) < cfg.score.audio_energy_threshold_global:
            audio_disabled = True

    if viclip_encoder is None:
        viclip_encoder = ViCLIPEncoder(cfg.viclip)
    if speaker_model is None:
        speaker_model = SpeakerEmbedder(cfg.speaker)
    if cfg.score.enable_clap_semantic and clap_model is None:
        clap_model = ClapEmbedder(cfg.score.clap)
    if cfg.score.enable_asc_weighting and asc_model is None:
        asc_model = AscClassifier(cfg.score.asc)

    pair_scores = compute_adjacent_shot_pair_scores(
        video_path=video_path,
        shots_sec=shots_sec,
        duration=duration,
        viclip=viclip_encoder,
        speaker=speaker_model,
        clap=clap_model,
        asc=asc_model,
        wav_full=wav_full,
        cfg=cfg.score,
        audio_disabled=audio_disabled
    )

    final_S = duration_weighted_avg(pair_scores, "score")
    final_V = duration_weighted_avg(pair_scores, "sim_viclip")
    final_A = duration_weighted_avg(pair_scores, "sim_audio")
    final_A_spk = duration_weighted_avg(pair_scores, "sim_spk")
    final_A_sem = duration_weighted_avg(pair_scores, "sim_sem")

    meta = {
        "video_path": video_path,
        "duration": duration,
        "num_shots": len(shots_sec),
        "num_pairs": len(pair_scores),
        "fallback_used": fallback_used,
    }
    return final_S, final_V, final_A, final_A_spk, final_A_sem, meta


# =============================
# CLI
# =============================
def parse_args():
    import argparse
    p = argparse.ArgumentParser()

    # Video list txt files dir
    _have_root = Path(__file__).resolve().parents[2]
    p.add_argument("--txt_dir", type=str, default=str(_have_root / "Path" / "Video_Path" / "Multi-Shot Consistency"))

    # Modification: changed shot_txt to shot_dir to receive corresponding folder
    p.add_argument("--shot_dir", type=str, default=str(_have_root / "Path" / "Shot_Path" / "Multi-Shot Consistency"))
    
    # Output dir for all score_xxx.txt
    p.add_argument("--out_dir", type=str, default="Score")

    # adaptive window
    p.add_argument("--video_ratio", type=float, default=0.25)
    p.add_argument("--audio_ratio", type=float, default=0.35)
    p.add_argument("--video_wmin", type=float, default=1.0)
    p.add_argument("--video_wmax", type=float, default=6.0)
    p.add_argument("--audio_wmin", type=float, default=1.5)
    p.add_argument("--audio_wmax", type=float, default=8.0)

    # embed clip lengths
    p.add_argument("--video_clip_sec", type=float, default=1.0)
    p.add_argument("--audio_clip_sec", type=float, default=2.0)
    p.add_argument("--video_shot_samples", type=int, default=4)
    p.add_argument("--video_edge_weight", type=float, default=0.2)

    # scoring
    p.add_argument("--alpha", type=float, default=0.8)
    p.add_argument("--audio_sr", type=int, default=48000)
    p.add_argument("--disable_clap_semantic", action="store_true")
    p.add_argument("--disable_asc_weighting", action="store_true")
    p.add_argument("--asc_rules_path", type=str, default="audioset_3class_rules.json")
    p.add_argument("--asc_sr", type=int, default=16000)
    p.add_argument("--asc_clip_seconds", type=float, default=10.0)
    p.add_argument("--no_clap_quantize_audio", action="store_true")

    # fallback when TransNet fails (shot count < 2) or after merging short shots
    p.add_argument("--fallback_window_sec", type=float, default=4.0)
    p.add_argument("--min_shot_sec", type=float, default=1.0)

    # ViCLIP
    p.add_argument("--viclip_device", type=str, default=None)
    p.add_argument("--viclip_sample_fps", type=float, default=8.0)
    p.add_argument("--viclip_max_read_frames", type=int, default=64)

    return p.parse_args()


def main():
    args = parse_args()
    SCRIPT_DIR = Path(__file__).resolve().parent

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    shot_dir = Path(args.shot_dir)
    if not shot_dir.exists():
        print(f"Warning: shot_dir not found: {shot_dir}. Will fall back to fixed time windows.")

    txt_files = list(txt_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.viclip_device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Configuration initialization (shot_txt will be updated in loop for recording, but actual use is the map passed in)
    cfg = PipelineConfig(
        shot_txt="",
        fallback_window_sec=args.fallback_window_sec,
        min_shot_sec=args.min_shot_sec,
        score=ScoreConfig(
            alpha=args.alpha,
            audio_sr=args.audio_sr,
            win=PairEdgeWindowConfig(
                video_ratio=args.video_ratio,
                audio_ratio=args.audio_ratio,
                video_wmin=args.video_wmin,
                video_wmax=args.video_wmax,
                audio_wmin=args.audio_wmin,
                audio_wmax=args.audio_wmax,
                video_clip_sec=args.video_clip_sec,
                audio_clip_sec=args.audio_clip_sec
            ),
            video_shot_samples=args.video_shot_samples,
            video_edge_weight=args.video_edge_weight,
            enable_clap_semantic=(not args.disable_clap_semantic),
            enable_asc_weighting=(not args.disable_asc_weighting),
            asc=AscConfig(
                device=device,
                asc_sr=args.asc_sr,
                clip_seconds=args.asc_clip_seconds,
                rules_path=args.asc_rules_path,
            ),
            clap=ClapConfig(
                device=device,
                quantize_audio=(not args.no_clap_quantize_audio),
            )
        ),
        viclip=ViCLIPConfig(
            device=device,
            sample_fps=args.viclip_sample_fps,
            max_read_frames=args.viclip_max_read_frames,
        ),
        speaker=SpeakerConfig(device=device),
    )

    print("Loading models...")
    viclip_encoder = ViCLIPEncoder(cfg.viclip)
    speaker_model = SpeakerEmbedder(cfg.speaker)
    clap_model = ClapEmbedder(cfg.score.clap) if cfg.score.enable_clap_semantic else None
    asc_model = AscClassifier(cfg.score.asc) if cfg.score.enable_asc_weighting else None
    print("Models loaded successfully.\n")

    for txt_file in sorted(txt_files):
        if txt_file.name.startswith("score_"):
            continue

        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")

        # Modification: attempt to load shot txt file with same name from Shot_Path directory
        current_shot_txt = shot_dir / txt_file.name
        if current_shot_txt.exists():
            print(f"Loading shots from: {current_shot_txt}")
            shot_map = load_shots_from_shot_txt(str(current_shot_txt))
        else:
            print(f"Warning: Shot file {current_shot_txt} not found. Will use fallback fixed windows.")
            shot_map = {}
        
        cfg.shot_txt = str(current_shot_txt) # Update record for subsequent reference
        print(f"=====================================")

        lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [Path(ln.strip()) for ln in lines_in_txt if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        lines = ["video,final_S,final_V,final_A,final_A_spk,final_A_sem,duration,num_shots,num_pairs,video_path"]
        finals_s, finals_v, finals_a = [], [], []
        finals_a_spk, finals_a_sem = [], []

        for vp in tqdm(videos, desc=f"Scoring {txt_file.name}"):
            try:
                S, V, A, A_spk, A_sem, meta = run_one_video_scores_only(
                    str(vp),
                    cfg,
                    shot_map=shot_map,
                    viclip_encoder=viclip_encoder,
                    speaker_model=speaker_model,
                    clap_model=clap_model,
                    asc_model=asc_model
                )

                if S is not None: finals_s.append(S)
                if V is not None: finals_v.append(V)
                if A is not None: finals_a.append(A)
                if A_spk is not None: finals_a_spk.append(A_spk)
                if A_sem is not None: finals_a_sem.append(A_sem)

                lines.append(
                    f"{vp.stem},"
                    f"{'' if S is None else f'{S:.6f}'},"
                    f"{'' if V is None else f'{V:.6f}'},"
                    f"{'' if A is None else f'{A:.6f}'},"
                    f"{'' if A_spk is None else f'{A_spk:.6f}'},"
                    f"{'' if A_sem is None else f'{A_sem:.6f}'},"
                    f"{meta.get('duration', 0.0):.3f},"
                    f"{meta.get('num_shots', '')},"
                    f"{meta.get('num_pairs', '')},"
                    f"{meta.get('video_path', '')}"
                )
            except Exception as e:
                lines.append(
                    f"{vp.stem},"
                    f",,,,,"
                    f",,,"
                    f"{str(vp)} ERROR: {str(e).replace(',', ';')}"
                )

        lines.append("")
        lines.append(f"ALL_VIDEOS_AVG_FINAL_S = {float(np.mean(finals_s)):.6f} (n={len(finals_s)})" if finals_s else "ALL_VIDEOS_AVG_FINAL_S = none")
        lines.append(f"ALL_VIDEOS_AVG_FINAL_V = {float(np.mean(finals_v)):.6f} (n={len(finals_v)})" if finals_v else "ALL_VIDEOS_AVG_FINAL_V = none")
        lines.append(f"ALL_VIDEOS_AVG_FINAL_A = {float(np.mean(finals_a)):.6f} (n={len(finals_a)})" if finals_a else "ALL_VIDEOS_AVG_FINAL_A = none")
        lines.append(f"ALL_VIDEOS_AVG_FINAL_A_SPK = {float(np.mean(finals_a_spk)):.6f} (n={len(finals_a_spk)})" if finals_a_spk else "ALL_VIDEOS_AVG_FINAL_A_SPK = none")
        lines.append(f"ALL_VIDEOS_AVG_FINAL_A_SEM = {float(np.mean(finals_a_sem)):.6f} (n={len(finals_a_sem)})" if finals_a_sem else "ALL_VIDEOS_AVG_FINAL_A_SEM = none")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {str(score_txt_path)}\n")


if __name__ == "__main__":
    main()
