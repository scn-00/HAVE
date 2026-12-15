# HAVE Benchmark

Holistic Audio-Video Evaluation (HAVE) benchmark for Text-to-Audio-Visual (T2AV) generation quality assessment.

> For an overview of the full repository (including the Adaptive Evaluation Agent and Citation), see the root [README.md](../README.md).

**Notes before running:**
- Pretrained model weights are downloaded automatically via `download_load_model.py` (set `HF_TOKEN` if downloading gated HuggingFace models).
- LLM/VLM-based dimensions (`Acoustic Fullness`, `Action`, `Atmosphere`, `Causality`, `Scale`, `Scene Consistency`, and `Condition Consistency/*/get_text.py`) require an OpenAI-compatible API endpoint configured via environment variables (`HAVE_LLM_API_KEY`, `HAVE_LLM_BASE_URL`) or CLI flags (`--llm_api_key`, `--llm_base_url`).
- Video dataset files are not bundled; replace `<DATASET_ROOT>` in `Path/` lists with your local dataset path.

---

## Project Structure

```
<repo_root>/                                # e.g. /path/to/HAVE/
├── videos/                                 # all video files ({id}.{model}.mp4)
└── code/
    ├── pretrained_models_weights/           # downloaded model weights
    └── HAVE/                                # this directory (source code root)
        ├── Prompt/
        │   └── id_prompt.csv               # generation prompts (for Condition Consistency)
        ├── envs/                            # environment files
        │   ├── requirements.txt             # core pip dependencies
        │   ├── requirements_full.txt        # full pip freeze for reproducibility
        │   └── environment.yml              # full conda env export
        ├── download_load_model.py           # download all pretrained model weights
        ├── get_shot.py                      # shot boundary detection (TransNetV2)
        ├── get_max_min_norm.py              # min-max score normalization across models
        ├── Path/
        │   ├── Video_Path/<dimension>/      # per-dimension video path lists
        │   └── Shot_Path/<dimension>/       # per-dimension shot boundaries
        ├── pretrained_models/               # local model code (ViCLIP, SyncNet, etc.)
        ├── Audio Quality/
        │   ├── Acoustic Fullness/           # Gemini (LLM video understanding)
        │   ├── Naturalness/                 # NISQA
        │   ├── Purity/                      # RoFormer (denoise) + SNR
        │   ├── Speech Clarity/              # DNSMOS
        │   └── Stability/                   # Resemblyzer + RMS + LUFS + Spectral
        ├── Audio-Video Consistency/
        │   ├── Action Consistency/          # Gemini (LLM video understanding)
        │   ├── Atmosphere Consistency/      # Gemini (LLM video understanding)
        │   ├── Audio-Video Plausibility/    # ImageBind
        │   ├── Causality Consistency/       # Gemini (LLM video understanding)
        │   ├── Lip Synchronization/         # SyncNet + S3FD
        │   ├── Multi-Shot Consistency/      # ViCLIP + ECAPA-TDNN + CLAP + HTS-AT (ASC)
        │   ├── Scale Consistency/           # Gemini (LLM video understanding)
        │   ├── Scene Consistency/           # Gemini (LLM video understanding)
        │   ├── Spatial Consistency/         # YOLO + ByteTrack + LUFS
        │   ├── Subject Consistency/         # DINOv1 + ECAPA-TDNN + WhisperX
        │   └── Time Synchronization/        # Synchformer + S3FD + Whisper
        ├── Condition Consistency/
        │   ├── Text-Audio Consistency/      # CLAP (HTSAT-base)
        │   ├── Text-Video Consistency/      # ViCLIP-L
        │   ├── Text-Video Style Consistency/ # CLIP ViT-B/32 (VBench appearance_style)
        │   └── Text-AV Consistency/ # ViCLIP-L + CLAP + ImageBind
        └── Video Quality/
            ├── Aesthetic Quality/           # CLIP ViT-L/14 + LAION Aesthetic Predictor (VBench)
            ├── Background Consistency/      # CLIP ViT-B/32 (VBench)
            ├── Human Clothes Consistency/   # LLaVA-Video (VBench-2.0)
            ├── Human Identity Consistency/  # RetinaFace + ArcFace (VBench-2.0)
            ├── Image Quality/               # MUSIQ (VBench)
            └── VBench/                      # VBench / VBench-2.0 upstream code
```

## Quick Start

### Step 0: Prepare Data

#### 0.1 Videos

Put all videos under `<repo_root>/videos/`, naming convention: `{id}.{model_name}.mp4`

```
<repo_root>/videos/
├── 1.LTX_2.mp4
├── 1.Seedance2.mp4
├── 2.LTX_2.mp4
└── ...
```

#### 0.2 Prompt File

Place the prompt CSV at `HAVE/Prompt/id_prompt.csv` (used by Condition Consistency dimensions).

#### 0.3 Video Path Lists

Under `Path/Video_Path/<dimension>/`, create one `.txt` per model. Each `.txt` lists the absolute paths of videos to evaluate, one per line:

```
# Path/Video_Path/Purity/LTX_2.txt
/path/to/videos/51.LTX_2.mp4
/path/to/videos/52.LTX_2.mp4
/path/to/videos/53.LTX_2.mp4
```

Each dimension has its own subfolder with the same set of model `.txt` files.

### Step 1: Install Dependencies

**Option A** - Core dependencies only (recommended):
```bash
pip install -r envs/requirements.txt
```

**Option B** - Full environment for exact reproducibility (pip):
```bash
pip install -r envs/requirements_full.txt
```

**Option C** - Full environment for exact reproducibility (conda):
```bash
conda env create -f envs/environment.yml
conda activate HAVE
```

System requirement: `ffmpeg` and `ffprobe` must be available in PATH.

### Step 2: Download Model Weights

```bash
cd HAVE/
python download_load_model.py
```

This downloads all pretrained models (DINO, Speaker, Whisper, ViCLIP, CLAP, YOLO, TransNetV2, etc.) to `<code_root>/pretrained_models_weights/`.

### Step 3: Run Shot Detection

```bash
python get_shot.py
```

Generates shot boundary files under `Path/Shot_Path/<dimension>/` for dimensions that need them (Multi-Shot Consistency, Audio-Video Plausibility, Text-AV Consistency).

### Step 4: Run Evaluations

#### 4.1 Audio Quality

```bash
cd "Audio Quality/Acoustic Fullness" && python calc_acoustic_fullness.py
cd "Audio Quality/Naturalness"       && python calc_naturalness.py
cd "Audio Quality/Purity"            && python calc_purity.py
cd "Audio Quality/Speech Clarity"    && python calc_speech_clarity.py
cd "Audio Quality/Stability"         && python calc_stability.py
```

#### 4.2 Audio-Video Consistency

```bash
cd "Audio-Video Consistency/Action Consistency"       && python calc_action_consistency.py
cd "Audio-Video Consistency/Atmosphere Consistency"    && python calc_atmosphere_consistency.py
cd "Audio-Video Consistency/Audio-Video Plausibility"  && python calc_video_audio_plausibility.py
cd "Audio-Video Consistency/Causality Consistency"     && python calc_causality_consistency.py
cd "Audio-Video Consistency/Lip Synchronization"       && python calc_lip_synchronization.py
cd "Audio-Video Consistency/Multi-Shot Consistency"    && python calc_multi_shot_consistency.py
cd "Audio-Video Consistency/Scale Consistency"         && python calc_scale_consistency.py
cd "Audio-Video Consistency/Scene Consistency"         && python calc_scene_consistency.py
cd "Audio-Video Consistency/Spatial Consistency"       && python calc_spatial_consistency.py
cd "Audio-Video Consistency/Subject Consistency"       && python calc_subject_consistency.py
cd "Audio-Video Consistency/Time Synchronization"      && python calc_time_synchronization.py
```

#### 4.3 Condition Consistency (has dependency order)

**Step A** - Generate text descriptions (Text-Audio, Text-Video and Text-Video Style must run first):

```bash
cd "Condition Consistency/Text-Audio Consistency" && python get_text.py
cd "Condition Consistency/Text-Video Consistency"  && python get_text.py
cd "Condition Consistency/Text-Video Style Consistency" && python get_text.py
```

**Step B** - Generate combined text descriptions (depends on Step A outputs):

```bash
cd "Condition Consistency/Text-AV Consistency" && python get_text.py
```

**Step C** - Run evaluations:

```bash
cd "Condition Consistency/Text-Audio Consistency"          && python calc_text_audio_consistency.py
cd "Condition Consistency/Text-Video Consistency"          && python calc_text_video_consistency.py
cd "Condition Consistency/Text-Video Style Consistency"    && python calc_text_video_style_consistency.py
cd "Condition Consistency/Text-AV Consistency"    && python calc_text_video_audio_consistency.py
```

#### 4.4 Video Quality

```bash
cd "Video Quality/Aesthetic Quality"         && python calc_aesthetic_quality.py
cd "Video Quality/Background Consistency"     && python calc_background_consistency.py
cd "Video Quality/Human Clothes Consistency"  && python calc_human_clothes_consistency.py
cd "Video Quality/Human Identity Consistency" && python calc_human_identity_consistency.py
cd "Video Quality/Image Quality"              && python calc_image_quality.py
```

VBench / VBench-2.0 upstream code lives under `Video Quality/VBench/` and is imported by the `calc_*.py` scripts above; no need to run it directly.

### Step 5: Score Normalization (Optional)

After all evaluations complete, run min-max normalization across all dimensions:

```bash
python get_max_min_norm.py
```

This reads each dimension's `Score/` directory, computes global min/max across all models within that dimension, and outputs normalized scores to the corresponding `Score_norm/` directory.

## Output Format

Each `calc_*.py` generates score files under its `Score/` directory:

```
Score/score_LTX_2.txt
Score/score_Seedance2.txt
...
```

All scores are normalized to **[0, 1]** range, where higher is better.
