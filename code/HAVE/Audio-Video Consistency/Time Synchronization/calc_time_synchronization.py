# calc_time_synchronization.py
# ---------------------------------------------------------------------
# Core Processing Logic (Audio-Visual Time Synchronization):
# Evaluates absolute temporal synchronization between visuals and audio in videos.
# Uses dual-track hybrid evaluation architecture of “Lip Sync + Event Sync” to address
# synchronization scoring failure in general generated videos due to non-speech scenes
# (pure music, ambient sound) or facial artifacts.
#
# 1. Video Segmentation and Standardization Preprocessing:
#    - To adapt to pretrained models, all videos undergo standardization checks at entry. If frame rate
#      is not 25fps, audio sample rate not 16000Hz, or resolution not 256x256, will force FFmpeg re-encoding.
#    - Uses sliding window strategy (default CLIP_LEN_SEC = 5.0 seconds, stride 5.0 seconds) for segmented
#      evaluation of long videos, ensuring local synchronization errors aren't masked by global average.
#
# 2. Modality Trigger Condition Detection (Condition Triggers):
#    Before scoring each Clip segment, first use dual detectors to judge “semantic attributes” of current segment:
#    - Visual condition (mouth_ratio): uses S3FD face detector to sample frames by stride, if face/mouth visible
#      ratio exceeds MOUTH_RATIO_TH (default 0.3), visual condition is met.
#    - Audio condition (speech_ratio): uses Whisper model's built-in VAD (Voice Activity Detection) to segment
#      audio, if valid speech ratio exceeds SPEECH_RATIO_TH (default 0.4), audio condition is met.
#
# 3. Lip Sync Evaluation (Lip Sync - based on Synchformer):
#    - Trigger condition: simultaneously meets above “mouth visible” and “speech present”.
#    - Calculation logic: feeds audio-video segment into Synchformer model. Model predicts probability distribution
#      of series of time offsets (Offset). Directly takes softmax probability of “Offset=0 (fully synchronized)”
#      class as current segment's lip_score, no longer doing Top-K truncation—avoids score cliffs from ranking
#      changes during cross-segment aggregation, while retaining model's true calibrated value for that class.
#      Low-confidence segments fall back at step 5 via LIP_FALLBACK_TH.
#    - Design rationale: this is industry gold standard for measuring “Talking Head” audio-visual alignment.
#
# 4. Event Sync Evaluation (Event Sync - based on physics and motion correlation):
#    - Trigger condition: lip evaluation not triggered, or lip evaluation triggered but “dynamic fallback” occurred (see point 5).
#    - Calculation logic:
#      * Visual energy: calculates mean absolute pixel difference between adjacent video frames, reflecting motion intensity.
#      * Audio energy: calculates RMS (root mean square) envelope of audio signal, reflecting volume magnitude.
#      * Noise filtering: only retains highlight intervals where audio RMS exceeds relative threshold within segment (SPEECH_RMS_REL_TH=0.2).
#      * Correlation: calculates Pearson correlation coefficient between “visual motion features” and “audio energy features”,
#        linearly maps to [0, 1] interval as event_score.
#    - Design rationale: for evaluating non-speaking scenes (e.g. knock sounds, explosion sounds, BGM drum beats), captures
#      beat alignment between physical actions and sounds.
#
# 5. Dynamic Degradation and Fusion Strategy (Dynamic Fallback):
#    To handle common local facial artifacts or brief audio distortions in generated videos:
#    - If current segment meets lip evaluation conditions, will prioritize calculating lip_score.
#    - Error tolerance mechanism: if calculated lip_score below fallback threshold (LIP_FALLBACK_TH = 0.4), system
#      considers current segment's facial features unreliable (possibly distorted face, or just background person speaking
#      but on-screen person not opening mouth), forcibly triggers [degradation], discards lip_score, switches to calculate
#      and adopt event_score instead.
#    - This mechanism ensures error tolerance in complex scenes, preventing individual artifacts from dragging down
#      overall video sync score.
#
# 6. Video-level Aggregation (Aggregation & Output):
#    - Takes simple average of all valid Clip scores to derive video's final Sync Score.
#    - Statistics and output detailed composition metrics: total evaluated segments (n_segments), segments using lip
#      strategy (lip_segments), and segments using event strategy (event_segments).
# ---------------------------------------------------------------------
# Code description:
#
# Dependencies:
#   - Ensure pretrained_models/Synchformer and related components in correct directory.
#   - Ensure pretrained_models/SyncNet/detectors contains S3FD face detection weights.
#   - Ensure Whisper model loads normally.
#
# Input:
#   - --txt_dir: Directory containing multiple video list .txt files; each .txt has one video absolute path per line.
#                Automatically skips files starting with “score_” to avoid treating previous output as input.
#
# Processing flow:
#   Each .txt list → process videos one by one → segment scoring (lip/event dual-track fusion) →
#   single video result simple average → write corresponding score_<stem>.txt
#
# Output:
#   - --out_dir: default “Score” (resolved to script directory for relative paths). Each input .txt corresponds to
#                one score_<stem>.txt, with column structure:
#     video, score, n_segments, lip_segments, event_segments,
#     avg_lip_score, avg_event_score, video_path
#                Appends ALL_VIDEOS_AVG_SCORE summary line at end of file.
#
# Robustness:
#   Single video processing exceptions won't interrupt current list loop, will record ERROR info in corresponding
#   row then continue.
# ---------------------------------------------------------------------


import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import torch
import torchvision
from omegaconf import OmegaConf
import numpy as np
from tqdm import tqdm

# --------- Configuration section (default values, all can be overridden by CLI; main() writes back to globals when launched per args) ---------
CLIP_LEN_SEC = 5.0
CLIP_STEP_SEC = 5.0
EXP_NAME = "24-01-04T16-39-21"
OFFSET_SEC = 0.0
DEVICE = "cuda"
KEEP_LAST_PARTIAL = True

MOUTH_RATIO_TH = 0.3
SPEECH_RATIO_TH = 0.4
SPEECH_RMS_REL_TH = 0.2  # relative to max RMS within the clip
FACE_DET_STRIDE = 1  # sample every N frames for face detection
FACE_CONF_TH = 0.5
FACE_SCALES = [0.25, 0.5, 1.0]
MIN_FACE_H = 40
LIP_FALLBACK_TH = 0.4
# -------------------------


def find_project_root(start: Path) -> Path:
    cur = start.resolve()
    for p in [cur] + list(cur.parents):
        if (p / "pretrained_models" / "Synchformer" / "example.py").exists():
            return p
    raise FileNotFoundError("Cannot find project root containing pretrained_models/Synchformer/example.py")


def ensure_synchformer_imports(synchformer_dir: Path):
    if str(synchformer_dir) not in sys.path:
        sys.path.insert(0, str(synchformer_dir))

    # motionformer_src lives under the visual extractor directory, not project root.
    motionformer_parent = synchformer_dir / "model" / "modules" / "feat_extractors" / "visual"
    if motionformer_parent.exists() and str(motionformer_parent) not in sys.path:
        sys.path.insert(0, str(motionformer_parent))


def get_video_duration_sec(video_path: Path) -> float:
    v, _, info = torchvision.io.read_video(str(video_path), pts_unit="sec")
    if v.numel() == 0:
        raise RuntimeError(f"Failed to read video frames: {video_path}")
    fps = float(info["video_fps"])
    return v.shape[0] / fps


def iter_clip_starts(duration_sec: float, clip_len_sec: float):
    t = 0.0
    eps = 1e-6
    while t + clip_len_sec <= duration_sec + eps:
        yield t
        t += CLIP_STEP_SEC
    if KEEP_LAST_PARTIAL and t < duration_sec - eps:
        yield t


def reencode_video(path, which_ffmpeg, out_dir, vfps=25, afps=16000, in_size=256):
    assert which_ffmpeg() != "", "Is ffmpeg installed? Check if the conda environment is activated."
    new_path = str(Path(out_dir) / f"{Path(path).stem}_{vfps}fps_{in_size}side_{afps}hz.mp4")
    cmd = [
        which_ffmpeg(),
        "-hide_banner", "-loglevel", "error",
        "-y", "-i", str(path),
        "-vf",
        f"fps={vfps},scale=iw*{in_size}/'min(iw,ih)':ih*{in_size}/'min(iw,ih)',"
        "crop='trunc(iw/2)'*2:'trunc(ih/2)'*2",
        "-ar", str(afps),
        new_path,
    ]
    subprocess.run(cmd, check=True)
    wav_path = new_path.replace(".mp4", ".wav")
    cmd_wav = [
        which_ffmpeg(),
        "-hide_banner", "-loglevel", "error",
        "-y", "-i", new_path,
        "-acodec", "pcm_s16le", "-ac", "1",
        wav_path,
    ]
    subprocess.run(cmd_wav, check=True)
    return new_path


def patch_config(cfg):
    cfg.model.params.afeat_extractor.params.ckpt_path = None
    cfg.model.params.vfeat_extractor.params.ckpt_path = None
    cfg.model.params.transformer.target = cfg.model.params.transformer.target.replace(
        ".modules.feature_selector.", ".sync_model."
    )
    return cfg


def load_synchformer(project_root: Path):
    synchformer_dir = project_root / "pretrained_models" / "Synchformer"
    ensure_synchformer_imports(synchformer_dir)

    from dataset.dataset_utils import get_video_and_audio
    from dataset.transforms import make_class_grid
    from scripts.train_utils import get_model, get_transforms, prepare_inputs
    from utils.utils import check_if_file_exists_else_download, which_ffmpeg

    cfg_path = str(synchformer_dir / "logs" / "sync_models" / EXP_NAME / f"cfg-{EXP_NAME}.yaml")
    ckpt_path = str(synchformer_dir / "logs" / "sync_models" / EXP_NAME / f"{EXP_NAME}.pt")

    check_if_file_exists_else_download(cfg_path)
    check_if_file_exists_else_download(ckpt_path)

    cfg = OmegaConf.load(cfg_path)
    cfg = patch_config(cfg)

    device = torch.device(DEVICE)
    _, model = get_model(cfg, device)
    ckpt = torch.load(ckpt_path, map_location=torch.device("cpu"), weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    max_off_sec = cfg.data.max_off_sec
    num_cls = cfg.model.params.transformer.params.off_head_cfg.params.out_features
    grid = make_class_grid(-max_off_sec, max_off_sec, num_cls)

    test_transform = get_transforms(cfg, ["test"])["test"]

    return {
        "cfg": cfg,
        "model": model,
        "grid": grid,
        "test_transform": test_transform,
        "prepare_inputs": prepare_inputs,
        "get_video_and_audio": get_video_and_audio,
        "which_ffmpeg": which_ffmpeg,
    }


def compute_offset_zero_prob(logits, grid):
    """Directly returns softmax probability corresponding to offset=0 (class closest to 0 in grid)."""
    off_probs = torch.softmax(logits, dim=-1)
    assert off_probs.shape[0] == 1, f"batch is larger than 1: {off_probs.shape}"
    off_probs = off_probs[0]
    grid_t = grid if torch.is_tensor(grid) else torch.as_tensor(list(grid))
    zero_idx = int(torch.argmin(torch.abs(grid_t - 0.0)))
    return float(off_probs[zero_idx])


def init_face_detector(device: str, project_root: Path):
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    try:
        from pretrained_models.SyncNet.detectors import s3fd as s3fd_mod
        from pretrained_models.SyncNet.detectors.s3fd import S3FD
    except Exception as exc:
        raise RuntimeError(
            "Failed to import S3FD face detector. "
            "Check that SyncNet dependencies (e.g., cv2) are installed."
        ) from exc
    weight_path = project_root / "pretrained_models" / "SyncNet" / "detectors" / "s3fd" / "weights" / "sfd_face.pth"
    s3fd_mod.PATH_WEIGHT = str(weight_path)
    det_device = device
    if det_device == "cuda" and not torch.cuda.is_available():
        det_device = "cpu"
    return S3FD(device=det_device)

def init_whisper_model(project_root: Path, device: str):
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from download_load_model import load_whisper_from_dir
    return load_whisper_from_dir(device=device)


def slice_clip(rgb, audio, meta, start_sec: float, clip_len_sec: float):
    vfps = float(meta["video"]["fps"][0])
    afps = float(meta["audio"]["framerate"][0])
    v_start = int(round(start_sec * vfps))
    v_len = int(round(clip_len_sec * vfps))
    a_start = int(round(start_sec * afps))
    a_len = int(round(clip_len_sec * afps))

    rgb_seg = rgb[v_start:v_start + v_len]
    audio_seg = audio[a_start:a_start + a_len]

    if rgb_seg.numel() == 0:
        rgb_seg = torch.zeros((v_len, 3, 256, 256), dtype=rgb.dtype)
    if audio_seg.numel() == 0:
        audio_seg = torch.zeros((a_len,), dtype=audio.dtype)

    if rgb_seg.shape[0] < v_len:
        pad = v_len - rgb_seg.shape[0]
        last = rgb_seg[-1:].repeat(pad, 1, 1, 1)
        rgb_seg = torch.cat([rgb_seg, last], dim=0)

    if audio_seg.shape[0] < a_len:
        pad = a_len - audio_seg.shape[0]
        last = audio_seg[-1:].repeat(pad)
        audio_seg = torch.cat([audio_seg, last], dim=0)

    return rgb_seg, audio_seg, vfps, afps


def mouth_visible_ratio(rgb_seg, detector):
    if rgb_seg.numel() == 0:
        return 0.0
    t = rgb_seg.shape[0]
    if t == 0:
        return 0.0

    idxs = list(range(0, t, FACE_DET_STRIDE))
    if not idxs:
        return 0.0

    detected = 0
    for i in idxs:
        frame = rgb_seg[i].permute(1, 2, 0).cpu().numpy()
        frame = frame.astype(np.uint8)
        frame = frame[:, :, ::-1]  # RGB -> BGR for cv2
        bboxes = detector.detect_faces(frame, conf_th=FACE_CONF_TH, scales=FACE_SCALES)
        if bboxes is None or len(bboxes) == 0:
            continue
        ok = False
        for x1, y1, x2, y2, _ in bboxes:
            if (y2 - y1) >= MIN_FACE_H:
                ok = True
                break
        if ok:
            detected += 1
    return detected / float(len(idxs))


def compute_event_sync_score(rgb_seg, audio_seg, vfps: float, afps: float):
    if rgb_seg.shape[0] < 2:
        return None
    frames = rgb_seg.float() / 255.0
    diff = (frames[1:] - frames[:-1]).abs().mean(dim=(1, 2, 3))

    spf = int(round(afps / vfps)) if vfps > 0 else 0
    if spf <= 0:
        return None
    need = rgb_seg.shape[0] * spf
    if audio_seg.shape[0] < need:
        pad = need - audio_seg.shape[0]
        last = audio_seg[-1:] if audio_seg.numel() > 0 else torch.zeros((1,), dtype=audio_seg.dtype)
        audio_seg = torch.cat([audio_seg, last.repeat(pad)], dim=0)
    audio_seg = audio_seg[:need]
    audio_frames = audio_seg.reshape(rgb_seg.shape[0], spf)
    audio_rms = torch.sqrt((audio_frames ** 2).mean(dim=1) + 1e-12)

    max_rms = float(audio_rms.max().item()) if audio_rms.numel() > 0 else 0.0
    if max_rms <= 0.0:
        return None
    th = SPEECH_RMS_REL_TH * max_rms
    active_idx = torch.nonzero(audio_rms > th, as_tuple=False).flatten()
    if active_idx.numel() == 0:
        return None
    start = int(active_idx[0].item())
    end = int(active_idx[-1].item())
    if start >= rgb_seg.shape[0] - 1:
        return None
    if end <= start:
        return None

    diff = diff[start:end]
    audio_rms = audio_rms[start + 1:end + 1]

    a = audio_rms
    v = diff
    if a.numel() == 0 or v.numel() == 0:
        return None

    a = a - a.mean()
    v = v - v.mean()
    denom = torch.sqrt((a * a).sum() * (v * v).sum())
    if denom.item() == 0.0:
        return None
    corr = (a * v).sum() / denom
    corr = float(corr.clamp(-1.0, 1.0))
    return max(0.0, min(1.0, (corr + 1.0) / 2.0))


def ensure_wav(video_path: str, target_sr: int = 16000, out_dir=None) -> str:
    if out_dir is None:
        wav_path = str(Path(video_path).with_suffix(".wav"))
    else:
        wav_path = str(Path(out_dir) / (Path(video_path).stem + ".wav"))
    if Path(wav_path).exists():
        return wav_path
    cmd = ["ffmpeg", "-y", "-i", video_path, "-ac", "1", "-ar", str(target_sr), wav_path]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return wav_path


def transcribe_speech_segments(model, wav_path: str):
    segments, _ = model.transcribe(
        wav_path,
        language=None,
        vad_filter=True,
        word_timestamps=False,
        beam_size=5,
    )
    segs = []
    for seg in segments:
        if seg.start is None or seg.end is None:
            continue
        if seg.end <= seg.start:
            continue
        segs.append((float(seg.start), float(seg.end)))
    return segs


def compute_speech_ratio_from_segments(segments, start_sec: float, clip_len_sec: float):
    if not segments:
        return 0.0
    end_sec = start_sec + clip_len_sec
    min_start = None
    max_end = None
    for s, e in segments:
        if e <= start_sec or s >= end_sec:
            continue
        ss = max(s, start_sec)
        ee = min(e, end_sec)
        if ee <= ss:
            continue
        if min_start is None or ss < min_start:
            min_start = ss
        if max_end is None or ee > max_end:
            max_end = ee
    if min_start is None or max_end is None or max_end <= min_start:
        return 0.0
    span = max_end - min_start
    return max(0.0, min(1.0, span / clip_len_sec))


def process_one_video(
    vp: Path,
    cfg,
    model,
    grid,
    test_transform,
    prepare_inputs,
    get_video_and_audio,
    which_ffmpeg,
    detector,
    whisper,
):
    """Scoring process for single video, returns (score, total, lip_segments, event_segments, avg_lip, avg_event, vid_path).

    If re-encoding needed (fps/sample rate/resolution not meeting standards), intermediate artifacts will be placed
    in temporary directory specific to this call. Function exit (including exceptions) will auto-cleanup with the
    with block, not leaving residual files like vis/ in working directory.
    Returned vid_path is always the original path passed by user for result traceability.
    """
    original_path = str(vp.resolve())

    # ensure correct fps/size once per video
    v, _, info = torchvision.io.read_video(original_path, pts_unit="sec")
    if v.numel() == 0:
        raise RuntimeError(f"Failed to read video frames: {vp}")
    _, h, w, _ = v.shape
    vfps_target = 25
    afps_target = 16000
    in_size = 256
    needs_reencode = (
        info["video_fps"] != vfps_target
        or info["audio_fps"] != afps_target
        or min(h, w) != in_size
    )

    with tempfile.TemporaryDirectory(prefix="sync_") as tmpdir:
        if needs_reencode:
            proc_path = reencode_video(
                original_path, which_ffmpeg, out_dir=tmpdir,
                vfps=vfps_target, afps=afps_target, in_size=in_size,
            )
        else:
            proc_path = original_path

        duration = get_video_duration_sec(Path(proc_path))
        starts = list(iter_clip_starts(duration, CLIP_LEN_SEC))
        if not starts:
            starts = [0.0]

        rgb, audio, meta = get_video_and_audio(proc_path, get_meta=True)
        wav_path = ensure_wav(proc_path, out_dir=tmpdir)
        speech_segments = transcribe_speech_segments(whisper, wav_path)

        total = 0
        lip_segments = 0
        event_segments = 0
        seg_scores = []
        lip_scores = []
        event_scores = []

        for s in starts:
            total += 1

            rgb_seg, audio_seg, vfps, afps = slice_clip(rgb, audio, meta, s, CLIP_LEN_SEC)
            mouth_ratio = mouth_visible_ratio(rgb_seg, detector)
            speech_ratio = compute_speech_ratio_from_segments(speech_segments, s, CLIP_LEN_SEC)

            if mouth_ratio >= MOUTH_RATIO_TH and speech_ratio >= SPEECH_RATIO_TH:
                item = dict(
                    video=rgb,
                    audio=audio,
                    meta=meta,
                    path=proc_path,
                    split="test",
                    targets={"v_start_i_sec": s, "offset_sec": OFFSET_SEC},
                )

                if not (min(grid) <= item["targets"]["offset_sec"] <= max(grid)):
                    print(
                        f"WARNING: offset_sec={item['targets']['offset_sec']} is outside the trained grid: {grid}"
                    )

                item = test_transform(item)
                batch = torch.utils.data.default_collate([item])
                aud, vid, _ = prepare_inputs(batch, torch.device(DEVICE))

                with torch.set_grad_enabled(False):
                    with torch.autocast("cuda", enabled=cfg.training.use_half_precision):
                        _, logits = model(vid, aud)

                lip_score = compute_offset_zero_prob(logits, grid)

                lip_segments += 1
                lip_scores.append(lip_score)
                if lip_score < LIP_FALLBACK_TH:
                    event_score = compute_event_sync_score(rgb_seg, audio_seg, vfps, afps)
                    if event_score is not None:
                        event_segments += 1
                        event_scores.append(event_score)
                        seg_scores.append(event_score)
                    else:
                        seg_scores.append(lip_score)
                else:
                    seg_scores.append(lip_score)
            else:
                event_score = compute_event_sync_score(rgb_seg, audio_seg, vfps, afps)
                if event_score is None:
                    continue
                event_segments += 1
                event_scores.append(event_score)
                seg_scores.append(event_score)

        score = sum(seg_scores) / len(seg_scores) if seg_scores else 0.0
        avg_lip = sum(lip_scores) / len(lip_scores) if lip_scores else 0.0
        avg_event = sum(event_scores) / len(event_scores) if event_scores else 0.0

    return score, total, lip_segments, event_segments, avg_lip, avg_event, original_path


def parse_args():
    import argparse
    p = argparse.ArgumentParser()

    # I/O
    p.add_argument(
        "--txt_dir", type=str,
        default=str(Path(__file__).resolve().parents[2] / "Path" / "Video_Path" / "Time Synchronization"),
        help="Directory containing multiple video list .txt files; each .txt has one video absolute path per line.",
    )
    p.add_argument(
        "--out_dir", type=str, default="Score",
        help="Output directory, relative paths resolved to directory where this script is located.",
    )

    # Clip windowing
    p.add_argument("--clip_len_sec", type=float, default=CLIP_LEN_SEC)
    p.add_argument("--clip_step_sec", type=float, default=CLIP_STEP_SEC)
    p.add_argument("--keep_last_partial", dest="keep_last_partial", action="store_true", default=KEEP_LAST_PARTIAL)
    p.add_argument("--no_keep_last_partial", dest="keep_last_partial", action="store_false")

    # Synchformer / device
    p.add_argument("--exp_name", type=str, default=EXP_NAME)
    p.add_argument("--offset_sec", type=float, default=OFFSET_SEC)
    p.add_argument("--device", type=str, default=DEVICE)

    # Trigger thresholds
    p.add_argument("--mouth_ratio_th", type=float, default=MOUTH_RATIO_TH)
    p.add_argument("--speech_ratio_th", type=float, default=SPEECH_RATIO_TH)
    p.add_argument("--lip_fallback_th", type=float, default=LIP_FALLBACK_TH)

    # Event sync
    p.add_argument("--speech_rms_rel_th", type=float, default=SPEECH_RMS_REL_TH)

    # Face detector
    p.add_argument("--face_det_stride", type=int, default=FACE_DET_STRIDE)
    p.add_argument("--face_conf_th", type=float, default=FACE_CONF_TH)
    p.add_argument(
        "--face_scales", type=str, default=",".join(str(x) for x in FACE_SCALES),
        help="Multi-scale list for S3FD detection, comma-separated (e.g., 0.25,0.5,1.0).",
    )
    p.add_argument("--min_face_h", type=int, default=MIN_FACE_H)

    return p.parse_args()


def main():
    warnings.filterwarnings(
        "ignore",
        message="An output with one or more elements was resized since it had shape",
    )
    args = parse_args()

    # Write CLI arguments back to module-level globals, allowing existing helper functions to access without signature changes.
    global CLIP_LEN_SEC, CLIP_STEP_SEC, EXP_NAME, OFFSET_SEC, DEVICE, KEEP_LAST_PARTIAL
    global MOUTH_RATIO_TH, SPEECH_RATIO_TH, SPEECH_RMS_REL_TH
    global FACE_DET_STRIDE, FACE_CONF_TH, FACE_SCALES, MIN_FACE_H, LIP_FALLBACK_TH
    CLIP_LEN_SEC = args.clip_len_sec
    CLIP_STEP_SEC = args.clip_step_sec
    EXP_NAME = args.exp_name
    OFFSET_SEC = args.offset_sec
    DEVICE = args.device
    KEEP_LAST_PARTIAL = args.keep_last_partial
    MOUTH_RATIO_TH = args.mouth_ratio_th
    SPEECH_RATIO_TH = args.speech_ratio_th
    SPEECH_RMS_REL_TH = args.speech_rms_rel_th
    FACE_DET_STRIDE = args.face_det_stride
    FACE_CONF_TH = args.face_conf_th
    FACE_SCALES = [float(x) for x in args.face_scales.split(",") if x.strip()]
    MIN_FACE_H = args.min_face_h
    LIP_FALLBACK_TH = args.lip_fallback_th

    script_dir = Path(__file__).resolve().parent
    project_root = find_project_root(script_dir)

    txt_dir = Path(args.txt_dir)
    if not txt_dir.exists():
        raise RuntimeError(f"txt_dir not found: {txt_dir}")

    txt_files = [p for p in sorted(txt_dir.glob("*.txt")) if not p.name.startswith("score_")]
    if not txt_files:
        raise RuntimeError(f"No .txt files found in {txt_dir}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = script_dir / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Models loaded once, shared by all txt lists.
    print("Loading models...")
    bundle = load_synchformer(project_root)
    cfg = bundle["cfg"]
    model = bundle["model"]
    grid = bundle["grid"]
    test_transform = bundle["test_transform"]
    prepare_inputs = bundle["prepare_inputs"]
    get_video_and_audio = bundle["get_video_and_audio"]
    which_ffmpeg = bundle["which_ffmpeg"]

    detector = init_face_detector(DEVICE, project_root)
    whisper = init_whisper_model(project_root, DEVICE)
    print("Models loaded successfully.\n")

    for txt_file in sorted(txt_files):
        print(f"=====================================")
        print(f"Processing list: {txt_file.name}")
        print(f"=====================================")

        lines_in_txt = txt_file.read_text(encoding="utf-8").splitlines()
        videos = [Path(ln.strip()) for ln in lines_in_txt if ln.strip()]

        if not videos:
            print(f"Empty list, skipping {txt_file.name}\n")
            continue

        out_lines = [
            "video,score,n_segments,lip_segments,event_segments,avg_lip_score,avg_event_score,video_path"
        ]
        all_scores = []

        for vp in tqdm(videos, desc=f"Scoring {txt_file.name}"):
            try:
                score, total, lip_segments, event_segments, avg_lip, avg_event, vid_path = process_one_video(
                    vp, cfg, model, grid, test_transform, prepare_inputs,
                    get_video_and_audio, which_ffmpeg, detector, whisper,
                )
                all_scores.append(score)
                out_lines.append(
                    f"{vp.stem},{score:.6f},{total},{lip_segments},{event_segments},"
                    f"{avg_lip:.6f},{avg_event:.6f},{vid_path}"
                )
            except Exception as e:
                out_lines.append(
                    f"{vp.stem},,,,,,,"
                    f"{str(vp)} ERROR: {str(e).replace(',', ';')}"
                )

        out_lines.append("")
        if all_scores:
            avg_score = sum(all_scores) / len(all_scores)
            out_lines.append(f"ALL_VIDEOS_AVG_SCORE = {avg_score:.6f} (n={len(all_scores)})")
        else:
            out_lines.append("ALL_VIDEOS_AVG_SCORE = none")

        score_txt_path = out_dir / f"score_{txt_file.stem}.txt"
        score_txt_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"Saved: {score_txt_path}\n")


if __name__ == "__main__":
    main()
