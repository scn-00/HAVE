#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import torch
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
from speechbrain.inference.speaker import EncoderClassifier
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import AutoModel, AutoProcessor
import os
import whisperx
import gdown
from ultralytics import YOLO
import pandas as pd
from huggingface_hub import hf_hub_download
from typing import Dict, Tuple, Optional
import sys
import laion_clap
from contextlib import contextmanager
import clip
from audio_separator.separator import Separator
import whisper
import urllib.request
import tarfile
import shutil
from typing import List
device = "cuda" if torch.cuda.is_available() else "cpu"

# Unified local root directory
LOCAL_ROOT = str(Path(__file__).resolve().parent.parent)

# torch.hub cache directory (DINO code + weights)
DINO_HUB_DIR = f"{LOCAL_ROOT}/pretrained_models_weights/torch_hub_dino"

# DINO
DINO_REPO = "facebookresearch/dino:main"
DINO_MODEL = "dino_vitb16"

# speaker
SPK_MODEL_SRC = "speechbrain/spkrec-ecapa-voxceleb"
SPK_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/spkrec-ecapa-voxceleb"

# Kaldi VoxCeleb x-vector + PLDA (M7)
KALDI_VOXCELEB_XVECTOR_URL = "https://kaldi-asr.org/models/7/0007_voxceleb_v2_1a.tar.gz"
KALDI_VOXCELEB_XVECTOR_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/kaldi_voxceleb_xvector_1a"

# whisper (faster-whisper)
WHISPER_MODEL = "large-v3"
WHISPER_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/faster_whisper"  # Model files will be cached in this directory
WHISPER_COMPUTE_TYPE = "float16" if device == "cuda" else "int8"


# Qwen LLM
QWEN_MODEL_SRC = "hf:Qwen/Qwen2.5-14B-Instruct"  # Can change to 3B/14B
QWEN_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/qwen2_5_14b_instruct"
QWEN_DTYPE = torch.float16 if device == "cuda" else torch.float32


# ViCLIP (OpenGVLab/ViCLIP)
VICLIP_MODEL_SRC = "hf:OpenGVLab/ViCLIP"
VICLIP_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/viclip_opengvlab_viclip"
VICLIP_REVISION = None  # Optional: specify commit/tag



# WhisperX
# WhisperX ASR (based on faster-whisper/ctranslate2)
WHISPERX_ASR_MODEL = "large-v3"  # Options: small/medium/large-v2/large-v3, etc.
WHISPERX_ASR_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/whisperx/asr"
WHISPERX_COMPUTE_TYPE = "float16"

# WhisperX align (alignment model: selected by language)
WHISPERX_ALIGN_LANG = "en"  # Common: en/zh/ja/ko/..., can also use detect then load
WHISPERX_ALIGN_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/whisperx/align"

# WhisperX diarization (optional: speaker diarization, depends on pyannote)
WHISPERX_DIAR_MODEL = "pyannote/speaker-diarization-3.1"
WHISPERX_DIAR_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/whisperx/diarization"
HF_TOKEN = os.environ.get("HF_TOKEN", None)  # Required for gated models

# TransNetV2 config
TRANSNETV2_REPO_ID = "Sn4kehead/TransNetV2"
TRANSNETV2_REVISION = "main"
TRANSNETV2_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/transnetv2"
TRANSNETV2_WEIGHTS = f"{TRANSNETV2_SAVEDIR}/transnetv2-pytorch-weights.pth"


# HST_Audio_Transformer config
HST_AUDIO_TRANSFORMER_GDRIVE_FOLDER_URL = ("https://drive.google.com/drive/folders/1f5VYMk0uos_YnuBshgmaTVioXbs7Kmz6")
HST_AUDIO_TRANSFOMRER_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/hst_audio_transformer"
# project_root = Path(__file__).resolve().parents[1]


AudioSet_CSV_PATH = str(Path(__file__).resolve().parent / "pretrained_models" / "HTS_Audio_Transformer" / "class_label_indice.csv")

# LAION-CLAP
LAION_CLAP_REPO_ID = "lukewys/laion_clap"
LAION_CLAP_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/laion_clap_lukewys"
LAION_CLAP_ALLOW_PATTERNS = None


# YOLO (Ultralytics) config
YOLO_MODEL_NAME = "yolo26x.pt"
YOLO_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/ultralytics_yolo"


# CLIP config
# Common options: ViT-B/32, ViT-B/16, ViT-L/14, RN50, RN101, RN50x4, RN50x16, RN50x64
CLIP_MODEL_NAME = "ViT-B/32"
CLIP_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/openai_clip"


# whisper_original
# whisper (openai-whisper)
OPENAI_WHISPER_MODEL = "medium"
OPENAI_WHISPER_SAVEDIR = f"{LOCAL_ROOT}/pretrained_models_weights/openai_whisper"



# ====================== DINO: Download/Load Split ======================
def download_dino_to_dir(
    hub_dir: str=DINO_HUB_DIR,
    repo: str = DINO_REPO,
    model: str = DINO_MODEL,
) -> None:
    """
    Trigger torch.hub download and cache (including repo code and weights) to hub_dir.
    Note: torch.hub's "download" is implemented as caching; this uses set_dir to specify cache directory.
    """
    hub_dir = str(Path(hub_dir))
    Path(hub_dir).mkdir(parents=True, exist_ok=True)

    torch.hub.set_dir(hub_dir)
    _ = torch.hub.load(repo, model, pretrained=True)


def load_dino_from_dir(
    hub_dir: str=DINO_HUB_DIR,
    device: str=device,
    repo: str = DINO_REPO,
    model: str = DINO_MODEL,
):
    """
    Load DINO model from torch.hub cache in specified hub_dir.
    If cache doesn't exist, torch.hub may still download from network; recommend calling download_dino_to_dir first.
    """
    hub_dir = str(Path(hub_dir))
    torch.hub.set_dir(hub_dir)

    m = torch.hub.load(repo, model, pretrained=True)
    m = m.to(device)
    m.eval()
    return m


# ====================== Speaker: Download/Load Split ======================
def download_speaker_to_dir(
    savedir: str=SPK_SAVEDIR,
    device: str=device,
    source: str = SPK_MODEL_SRC,
) -> None:
    """
    Trigger SpeechBrain download/extract speaker model to savedir.
    Note: SpeechBrain's download mechanism is handled internally by from_hparams.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    _ = EncoderClassifier.from_hparams(
        source=source,
        savedir=savedir,
        run_opts={"device": device},
    )


def load_speaker_from_dir(
    savedir: str=SPK_SAVEDIR,
    device: str=device,
    source: str = SPK_MODEL_SRC,
):
    """
    Load speaker model from local savedir (usually won't re-download if files are complete).
    """
    savedir = str(Path(savedir))
    spk = EncoderClassifier.from_hparams(
        source=source,
        savedir=savedir,
        run_opts={"device": device},
    )
    return spk
# ===============================================================

def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    urllib.request.urlretrieve(url, str(dst))


def _has_kaldi_root_layout(p: Path) -> bool:
    # Some packages don't ship conf/, but should at least have exp/
    return (p / "exp").exists()


def _find_kaldi_model_root(savedir: str) -> Path:
    root = Path(savedir)
    if _has_kaldi_root_layout(root):
        return root
    # Common case: tarball expands into a single subdir
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    for sd in subdirs:
        if _has_kaldi_root_layout(sd):
            return sd
    raise FileNotFoundError(f"Kaldi model root not found under {savedir}")


def _find_first(root: Path, names: List[str]) -> Optional[Path]:
    for name in names:
        hits = list(root.rglob(name))
        if hits:
            return hits[0]
    return None


def download_kaldi_voxceleb_xvector_to_dir(
    savedir: str = KALDI_VOXCELEB_XVECTOR_SAVEDIR,
    url: str = KALDI_VOXCELEB_XVECTOR_URL,
) -> None:
    """
    Download and extract Kaldi VoxCeleb x-vector 1a model package (including PLDA backend).
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    tar_path = Path(savedir) / Path(url).name
    _download_file(url, tar_path)
    # Extract if not already extracted
    root = Path(savedir)
    has_exp_conf = any((p / "exp").exists() and (p / "conf").exists() for p in [root] + list(root.iterdir()) if p.is_dir())
    if not has_exp_conf:
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(path=savedir)


def load_kaldi_voxceleb_xvector_from_dir(
    savedir: str = KALDI_VOXCELEB_XVECTOR_SAVEDIR,
) -> Dict[str, Path]:
    """
    Load Kaldi VoxCeleb x-vector + PLDA asset paths from local directory.
    Returns dict containing key file paths.
    """
    root = _find_kaldi_model_root(savedir)
    assets = {
        "root": root,
        "plda": _find_first(root, ["plda"]),
        "mean_vec": _find_first(root, ["mean.vec", "mean_xvec", "xvector_mean.vec"]),
        "transform_mat": _find_first(root, ["transform.mat"]),
        "xvector_nnet": _find_first(root, ["final.raw", "final.mdl"]),
        "xvector_config": _find_first(root, ["extract.config", "xvector_nnet_1a.config", "xvector.config"]),
        "mfcc_conf": _find_first(root, ["mfcc.conf"]),
    }
    return assets



# ====================== Whisper(faster-whisper): Download/Load Split ======================
# Use faster-whisper for transcription (fast)
# Use WhisperX's align module for word-level timestamp alignment (accurate)
def download_whisper_to_dir(
    savedir: str = WHISPER_SAVEDIR,
    model_name: str = WHISPER_MODEL,
    device: str = device,
    compute_type: str = WHISPER_COMPUTE_TYPE,
) -> None:
    """
    Trigger faster-whisper download/cache model to savedir (download_root).
    faster-whisper doesn't have explicit "download()", it auto-downloads to download_root during instantiation.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    _ = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        download_root=savedir,
    )


def load_whisper_from_dir(
    savedir: str = WHISPER_SAVEDIR,
    model_name: str = WHISPER_MODEL,
    device: str = device,
    compute_type: str = WHISPER_COMPUTE_TYPE,
) -> WhisperModel:
    """
    Load faster-whisper model from local savedir (usually won't re-download if local files are complete).
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        download_root=savedir,
    )
    return model



# ====================== HF snapshot download helper ======================
def _hf_snapshot_download(repo_id: str, savedir: str, revision: str | None = None) -> None:
    
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=savedir,
        local_dir_use_symlinks=False,
    )

    if "ViCLIP" in repo_id:
        snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=LOCAL_ROOT + '/pretrained_models_weights/ViClip',
        allow_patterns=["*.py", "*.ipynb", "*.md"],
        )


# ====================== ViCLIP: Download/Load Split ======================
def download_viclip_to_dir(
    savedir: str = VICLIP_SAVEDIR,
    source: str = VICLIP_MODEL_SRC,
    revision: str | None = VICLIP_REVISION,
) -> None:
    """
    Trigger HF download OpenGVLab/ViCLIP to savedir.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    if not source.startswith("hf:"):
        raise ValueError("VICLIP_MODEL_SRC must start with 'hf:'")
    repo_id = source.replace("hf:", "").strip()
    _hf_snapshot_download(repo_id, savedir, revision=revision)



def load_viclip_from_dir(
    ckpt_path: str=VICLIP_SAVEDIR+'/ViCLIP-L_InternVid-FLT-10M.pth',
    size: str = "l",  # "l" or "b"
):
    """
    Load ViCLIP model from local ckpt_path (using get_viclip provided by the repo).
    """
    ckpt_path = str(Path(ckpt_path))
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"ckpt not found: {ckpt_path}")

    from HAVE.pretrained_models.viclip.simple_tokenizer import SimpleTokenizer as _Tokenizer
    from HAVE.pretrained_models.viclip.viclip import ViCLIP

    clip_candidates = {'viclip':None, 'clip':None}

    def get_viclip(name='viclip', clip_candidates=clip_candidates):
        m = clip_candidates[name]
        if m is None:
            if name == 'viclip':
                tokenizer = _Tokenizer(VICLIP_SAVEDIR)
                vclip = ViCLIP(tokenizer,VICLIP_SAVEDIR)
                m = (vclip, tokenizer)
            else:
                raise Exception('the target clip model is not found.')
        return m
    model = get_viclip()
    return model





# ====================== Qwen: Download/Load Split ======================
def download_qwen_to_dir(
    savedir: str = QWEN_SAVEDIR,
    source: str = QWEN_MODEL_SRC,
) -> None:
    """
    Trigger HF download Qwen to savedir.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    if not source.startswith("hf:"):
        raise ValueError("QWEN_MODEL_SRC must start with 'hf:'")
    repo_id = source.replace("hf:", "").strip()
    _hf_snapshot_download(repo_id, savedir, revision=None)


def load_qwen_from_dir(
    savedir: str = QWEN_SAVEDIR,
    device: str = device,
    dtype: torch.dtype = QWEN_DTYPE,
):
    """
    Load Qwen (Transformers) from local savedir.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(savedir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        savedir,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    model.eval()
    return tok, model



# ====================== General: Redirect HF/torch cache to savedir ======================
def _set_hf_cache_env(cache_root: str) -> None:
    """
    Redirect HuggingFace/Transformers/torch cache directories to cache_root,
    for "download to specified directory".
    """
    cache_root = str(Path(cache_root))
    Path(cache_root).mkdir(parents=True, exist_ok=True)

    # HuggingFace Hub cache
    os.environ["HF_HOME"] = cache_root
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(Path(cache_root) / "hub")
    # Transformers cache (some models may use)
    os.environ["TRANSFORMERS_CACHE"] = str(Path(cache_root) / "transformers")
    # torch cache (some dependencies may use)
    os.environ["TORCH_HOME"] = str(Path(cache_root) / "torch")



# ====================== WhisperX ASR: Download/Load Split ======================
def download_whisperx_asr_to_dir(
    savedir: str = WHISPERX_ASR_SAVEDIR,
    model_name: str = WHISPERX_ASR_MODEL,
    device: str = device,
    compute_type: str = WHISPERX_COMPUTE_TYPE,
) -> None:
    """
    Trigger WhisperX ASR model download and cache to savedir (redirect cache via environment variables).
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_hf_cache_env(savedir)

    # WhisperX internally triggers model download/cache
    _ = whisperx.load_model(model_name, device=device, compute_type=compute_type)


def load_whisperx_asr_from_dir(
    savedir: str = WHISPERX_ASR_SAVEDIR,
    model_name: str = WHISPERX_ASR_MODEL,
    device: str = device,
    compute_type: str = WHISPERX_COMPUTE_TYPE,
):
    """
    Load WhisperX ASR model from local savedir's corresponding cache (usually won't re-download).
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_hf_cache_env(savedir)

    asr = whisperx.load_model(
    "large-v3",
    device="cuda",
    compute_type="float16",
    vad_method="silero",
    )
    return asr


# ====================== WhisperX Align: Download/Load Split ======================
def download_whisperx_align_to_dir(
    savedir: str = WHISPERX_ALIGN_SAVEDIR,
    language_code: str = WHISPERX_ALIGN_LANG,
    device: str = device,
) -> None:
    """
    Trigger WhisperX alignment model download and cache to savedir.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_hf_cache_env(savedir)

    _ = whisperx.load_align_model(language_code=language_code, device=device)


def load_whisperx_align_from_dir(
    savedir: str = WHISPERX_ALIGN_SAVEDIR,
    language_code: str = WHISPERX_ALIGN_LANG,
    device: str = device,
):
    """
    Load alignment model from local savedir's corresponding cache.
    Returns: (align_model, metadata)
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_hf_cache_env(savedir)

    align_model, metadata = whisperx.load_align_model(language_code=language_code, device=device)
    return align_model, metadata


# ====================== WhisperX Diarization: Download/Load Split (Optional) ======================
def download_whisperx_diarization_to_dir(
    savedir: str = WHISPERX_DIAR_SAVEDIR,
    model_name: str = WHISPERX_DIAR_MODEL,
    hf_token: str | None = HF_TOKEN,
    device: str = device,
) -> None:
    """
    Trigger pyannote diarization model download and cache to savedir.
    Note: Many pyannote models require HF_TOKEN (and agreeing to terms/having permissions).
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_hf_cache_env(savedir)
    from whisperx.diarize import DiarizationPipeline
    _ = DiarizationPipeline(model_name=model_name, use_auth_token=hf_token, device=device)
    # WhisperX's DiarizationPipeline internally pulls pyannote pipeline from HF


def load_whisperx_diarization_from_dir(
    savedir: str = WHISPERX_DIAR_SAVEDIR,
    model_name: str = WHISPERX_DIAR_MODEL,
    hf_token: str | None = HF_TOKEN,
    device: str = device,
):
    """
    Load diarization pipeline from local savedir's corresponding cache.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_hf_cache_env(savedir)
    from whisperx.diarize import DiarizationPipeline
    diarize_pipeline = DiarizationPipeline(
        model_name=model_name,
        use_auth_token=hf_token,
        device=device,
    )
    return diarize_pipeline



# ====================== TransNetV2: Download/Load Split ======================
def download_transnetv2_to_dir(
    savedir: str = TRANSNETV2_SAVEDIR,
    repo_id: str = TRANSNETV2_REPO_ID,
    revision: str | None = TRANSNETV2_REVISION,
    token: str | None = HF_TOKEN,
) -> None:
    """
    Trigger HF download Sn4kehead/TransNetV2 to savedir.
    For private/gated repositories, set environment variable HF_TOKEN.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        local_dir=savedir,
        local_dir_use_symlinks=False,
        token=token,
    )

    print("Done.")
    print(f"Repo downloaded to: {os.path.abspath(savedir)}")


def load_transnetv2_from_dir(
    weights_path: str = TRANSNETV2_WEIGHTS,
    device: str | None = None,
):
    """
    Load TransNetV2 from local weights, and set eval + device.
    """
    from HAVE.pretrained_models.TransNetV2.inference.transnetv2_pytorch import TransNetV2
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    weights_path = str(Path(weights_path))
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"TransNetV2 weights not found: {weights_path}")

    model = TransNetV2()
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model




# ====================== HST_Audio_Transformer: Download/Load Split ======================
def download_hst_audio_transformer_to_dir(
    savedir: str = HST_AUDIO_TRANSFOMRER_SAVEDIR,
    folder_url: str = HST_AUDIO_TRANSFORMER_GDRIVE_FOLDER_URL,
    use_cookies: bool = False,
) -> None:
    """
    Download HST_audio_transformer model folder from Google Drive to savedir.
    For non-public folders, may need use_cookies=True (requires available cookies on local machine).
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    gdown.download_folder(
        url=folder_url,
        output=savedir,
        quiet=False,
        use_cookies=use_cookies,
    )

    print("Done.")
    print(f"HST_audio_transformer downloaded to: {os.path.abspath(savedir)}")


# ====================== labels ======================
def load_label_map() -> Dict[int, str]:
    """
    Expects columns to include index/display_name (or similar names), with automatic compatibility.
    Returns: idx2label: {class_id(int): label(str)}
    """
    df = pd.read_csv(AudioSet_CSV_PATH)
    idx2label: Dict[int, str] = {}

    possible_idx_cols = ["index", "idx", "class_index"]
    possible_label_cols = ["display_name", "label", "class", "name"]

    idx_col = next((c for c in possible_idx_cols if c in df.columns), None) or df.columns[0]
    label_col = next((c for c in possible_label_cols if c in df.columns), None) or df.columns[-1]

    for _, row in df.iterrows():
        idx2label[int(row[idx_col])] = str(row[label_col])

    return idx2label


# ====================== model build ======================
def build_hst_model(device: torch.device) -> torch.nn.Module:
    """
    Build HTSAT according to your repo's config.
    Note: When using AudioSet ckpt, config.classes_num must be 527.
    """

    from HAVE.pretrained_models.HTS_Audio_Transformer.model.htsat import HTSAT_Swin_Transformer
    from HAVE.pretrained_models.HTS_Audio_Transformer import config
    model = HTSAT_Swin_Transformer(
        spec_size=config.htsat_spec_size,
        patch_size=config.htsat_patch_size,
        in_chans=1,
        num_classes=config.classes_num,
        window_size=config.htsat_window_size,
        config=config,
        depths=config.htsat_depth,
        embed_dim=config.htsat_dim,
        patch_stride=config.htsat_stride,
        num_heads=config.htsat_num_head,
    ).to(device)
    model.eval()
    return model


# ====================== checkpoint ======================
def load_hst_checkpoint(
    model: torch.nn.Module,
    ckpt_path: str,
    device: torch.device,
    strict: bool = False,
) -> None:
    ckpt = torch.load(ckpt_path, map_location=device)

    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    # Some ckpt files have "sed_model." prefix
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith("sed_model."):
            k = k.replace("sed_model.", "", 1)
        new_state[k] = v

    missing, unexpected = model.load_state_dict(new_state, strict=strict)
    if missing:
        print(f"[WARN] Missing keys: {len(missing)} (first 10) {missing[:10]}")
    if unexpected:
        print(f"[WARN] Unexpected keys: {len(unexpected)} (first 10) {unexpected[:10]}")


# ====================== one-call loader ======================
def load_hst_audioset_from_dir(
    ckpt_path: str = f"{HST_AUDIO_TRANSFOMRER_SAVEDIR}/AudioSet/HTSAT_AudioSet_Saved_6.ckpt",
    device: Optional[str] = None,   # "cuda"/"cpu"/None
    strict: bool = False,
) -> Tuple[torch.nn.Module, Dict[int, str]]:
    """
    Returns in one call:
      - model: loaded weights, eval mode
      - idx2label
      - device(torch.device)
    """
    if device is None:
        device_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_t = torch.device(device)

    ckpt_path = str(Path(ckpt_path))
 

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    idx2label = load_label_map()
    model = build_hst_model(device_t)
    load_hst_checkpoint(model, ckpt_path, device_t, strict=strict)
    model.eval()

    return model, idx2label



# ====================== LAION-CLAP: Download/Load Split ======================
def download_laion_clap_to_dir(
    savedir: str = LAION_CLAP_SAVEDIR,
    repo_id: str = LAION_CLAP_REPO_ID,
    revision: str | None = None,
    token: str | None = HF_TOKEN,
    allow_patterns = LAION_CLAP_ALLOW_PATTERNS,
) -> None:
    """
    Trigger HF download lukewys/laion_clap to savedir.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        local_dir=savedir,
        local_dir_use_symlinks=False,
        token=token,
        allow_patterns=allow_patterns,
    )

    print("Done.")
    print(f"LAION-CLAP repo downloaded to: {os.path.abspath(savedir)}")


@contextmanager
def suppress_stdout_stderr(enabled: bool = True):
    if not enabled:
        yield
        return
    with open(os.devnull, "w") as devnull:
        old_out, old_err = sys.stdout, sys.stderr
        try:
            sys.stdout, sys.stderr = devnull, devnull
            yield
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def load_laion_clap_from_dir(
    savedir: str = LAION_CLAP_SAVEDIR,
    device: str = device,
    enable_fusion: bool = False,
):
    """
    Load laion_clap model from local savedir, using the load_ckpt() logic from your example.
    Key point: Point HF cache to savedir so load_ckpt() will prioritize local files and avoid redundant downloads.
    """

    model = laion_clap.CLAP_Module(enable_fusion=enable_fusion, amodel= 'HTSAT-base', device=device)

    # Here according to your example: no parameters, use default checkpoint
    # If local cache is complete, it basically won't download again

    # Key: silence the large amount of print from load_ckpt()
    with suppress_stdout_stderr(enabled=True):
        # import warnings
        # warnings.filterwarnings("ignore", category=FutureWarning)
        # warnings.filterwarnings("ignore", category=UserWarning)
        model.load_ckpt(savedir + "/music_speech_audioset_epoch_15_esc_89.98.pt")
    model.eval()
    return model




# ====================== YOLO: Download/Load Split ======================
def download_yolo_to_dir(
    savedir: str = YOLO_SAVEDIR,
    model_name: str = YOLO_MODEL_NAME,
) -> str:
    """
    Trigger Ultralytics YOLO weight download and save weight file to savedir.
    Explanation: Ultralytics automatically downloads weights on first load; here by copying/saving the weight file to savedir,
    we achieve "download to specified directory" with controllable disk persistence.
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)

    model = YOLO(model_name)
    # Try to get actual weight file path from model.ckpt_path (if exists); otherwise directly save a copy locally
    dst = str(Path(savedir) / model_name)
    try:
        ckpt_path = getattr(model, "ckpt_path", None)
        if ckpt_path and os.path.isfile(ckpt_path):
            # Copy to specified directory (avoid relying on default cache location)
            import shutil
            shutil.copy2(ckpt_path, dst)
        else:
            # Fallback: save current model weights to specified directory
            model.save(dst)
    except Exception:
        # Another fallback: directly save
        model.save(dst)

    return dst


def load_yolo_from_dir(
    weights_path: str | None = None,
    savedir: str = YOLO_SAVEDIR,
    model_name: str = YOLO_MODEL_NAME,
    device: str = device,
) -> YOLO:
    """
    Load YOLO model from local weight file; if weights_path=None, defaults to savedir/model_name.
    """
    if weights_path is None:
        weights_path = str(Path(savedir) / model_name)

    weights_path = str(Path(weights_path))
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"YOLO weights not found: {weights_path}. "
                                f"Please run download_yolo_to_dir() first.")

    model = YOLO(weights_path)
    model.to(device)
    return model


# ====================== CLIP: Download/Load Split ======================
def _set_clip_cache_env(cache_dir: str) -> None:
    """
    Point CLIP/torch cache to cache_dir, facilitating "download to specified directory".
    """
    cache_dir = str(Path(cache_dir))
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = cache_dir  # CLIP internally typically reuses torch.hub/torch cache mechanism


def download_clip_to_dir(
    savedir: str = CLIP_SAVEDIR,
    model_name: str = CLIP_MODEL_NAME,
    device: str = device,
) -> None:
    """
    Trigger OpenAI CLIP weight download and cache to savedir (redirect cache via TORCH_HOME).
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_clip_cache_env(savedir)

    _ = clip.load(model_name, device=device, jit=False)  # First time will download and cache


def load_clip_from_dir(
    savedir: str = CLIP_SAVEDIR,
    model_name: str = CLIP_MODEL_NAME,
    device: str = device,
):
    """
    Load CLIP from local savedir corresponding cache (if cache is complete, usually won't download again).
    Returns: (model, preprocess)
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_clip_cache_env(savedir)

    model, preprocess = clip.load(model_name, device=device, jit=False)
    model.eval()
    return model, preprocess






# ====================== whisper: Download/Load Split ======================

def _set_openai_whisper_cache_env(cache_root: str) -> None:
    """
    Try to redirect whisper cache directory to cache_root.
    Explanation: Different systems/versions of whisper may use different cache rules,
    here we set multiple environment variables for compatibility.
    """
    cache_root = str(Path(cache_root))
    Path(cache_root).mkdir(parents=True, exist_ok=True)

    # Common XDG cache root (many libraries will follow)
    os.environ["XDG_CACHE_HOME"] = cache_root

    # whisper/torch/hf related fallbacks (may not all be used, but safe)
    os.environ["TORCH_HOME"] = str(Path(cache_root) / "torch")
    os.environ["HF_HOME"] = str(Path(cache_root) / "hf")

    # Some whisper fork/wrapper will read this
    os.environ["WHISPER_CACHE_DIR"] = str(Path(cache_root) / "whisper")


def download_openai_whisper_to_dir(
    savedir: str = OPENAI_WHISPER_SAVEDIR,
    model_name: str = OPENAI_WHISPER_MODEL,
    device: str | None = None,
) -> str:
    """
    Trigger openai-whisper download model to savedir (redirect to savedir as much as possible).
    Returns: expected model cache directory (for troubleshooting).
    """
    savedir = str(Path(savedir))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_openai_whisper_cache_env(savedir)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Prefer using whisper.load_model(download_root=...) (if your current whisper version supports it)
    try:
        _ = whisper.load_model(model_name, device=device, download_root=savedir)
    except TypeError:
        # Older version doesn't support download_root: can only rely on environment variables/default cache
        _ = whisper.load_model(model_name, device=device)


def load_openai_whisper_from_dir():
    """
    Load openai-whisper model from local directory (usually won't download again).
    External direct call: model = load_whisper_from_dir()
    """
    savedir = str(Path(OPENAI_WHISPER_SAVEDIR))
    Path(savedir).mkdir(parents=True, exist_ok=True)
    _set_openai_whisper_cache_env(savedir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = whisper.load_model(
            OPENAI_WHISPER_MODEL,
            device=device,
            download_root=savedir,
        )
    except TypeError:
        model = whisper.load_model(
            OPENAI_WHISPER_MODEL,
            device=device,
        )

    return model

if __name__ == "__main__":
    download_dino_to_dir()
    download_speaker_to_dir()
    download_whisper_to_dir()
    download_viclip_to_dir()
    download_qwen_to_dir()
    download_whisperx_asr_to_dir()
    download_whisperx_align_to_dir()
    download_whisperx_diarization_to_dir()
    download_transnetv2_to_dir()
    download_hst_audio_transformer_to_dir()
    download_laion_clap_to_dir()
    download_yolo_to_dir()
    download_clip_to_dir()
    download_openai_whisper_to_dir()
    download_kaldi_voxceleb_xvector_to_dir()
