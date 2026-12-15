# HAVE: A Hierarchical and Fine-Grained Evaluation Framework for Text-to-Audio-Visual Generation

Official repository for the **AAAI 2027** paper:

> **HAVE: A Hierarchical and Fine-Grained Evaluation Framework for Text-to-Audio-Visual Generation**  
> Chunnan Shang¹, Xue Yang², Wenjie Zhou², Yuanyang Li¹, Jianshan Zhao², Pengfei Zhang², En Lin², Haijun Li², Longyue Wang², Weihua Luo², Gaoang Wang¹*, Hongwei Wang¹*  
> ¹Zhejiang University, Hangzhou, China &nbsp;|&nbsp; ²Alibaba Group, Hangzhou, China  
> *Corresponding authors

---

## Overview

**HAVE (Hierarchical Audio-Visual Evaluation)** is a fine-grained, sample-adaptive evaluation framework for Text-to-Audio-Visual (T2AV) generation models.

- **25 Fine-Grained Dimensions across 4 Domains**:
  - **Video Quality (5)**: Image Quality, Aesthetic Quality, Background Consistency, Human Identity Consistency, Human Clothes Consistency
  - **Audio Quality (5)**: Stability, Purity, Acoustic Fullness, Naturalness, Speech Clarity
  - **Audio-Video Consistency (11)**: Subject Consistency, Action Consistency, Scene Consistency, Causality Consistency, Scale Consistency, Spatial Consistency, Atmosphere Consistency, Lip Synchronization, Time Synchronization, Multi-Shot Consistency, Audio-Video Plausibility
  - **Condition Consistency (4)**: Text-Video Consistency, Text-Audio Consistency, Text-AV Consistency, Text-Video Style Consistency
- **Dedicated Evaluators**: Combines calibrated task-specific models and MLLM-based scorers aligned with expert human annotations.
- **Adaptive Evaluation Agent**: Automatically recognizes video/audio content, selects applicable dimensions for each sample, runs the corresponding HAVE evaluators, and generates a structured diagnostic report.

---

## Repository Structure

```text
.
├── HAVE/                         # Core 25-dimension evaluators and utilities
│   ├── Audio Quality/            # 5 audio quality evaluators
│   ├── Audio-Video Consistency/  # 11 cross-modal consistency evaluators
│   ├── Condition Consistency/    # 4 prompt-following evaluators
│   ├── Video Quality/            # 5 video quality evaluators
│   ├── Prompt/                   # Prompt CSV (id_prompt.csv)
│   ├── Images/                   # Reference images for text+image conditions
│   ├── Path/                     # Per-dimension video & shot path templates
│   ├── envs/                     # requirements.txt, requirements_full.txt, environment.yml
│   ├── download_load_model.py    # Pretrained model weight downloader
│   ├── get_shot.py               # Shot boundary detection (TransNetV2)
│   └── README.md                 # Detailed HAVE evaluator guide
├── Agent/                        # Sample-adaptive evaluation agent
│   ├── core/                     # Orchestrator, LLM client, prompts, state
│   ├── dataset/                  # Input JSONL builder & loaders
│   ├── registry/                 # 25-dimension catalog & script adapters
│   ├── tools/                    # Recognition, selection, execution, report tools
│   ├── config.yaml               # Runtime & model configuration
│   ├── .env.example              # API key template (copy to .env)
│   └── README.md                 # Detailed Agent usage guide
└── videos/                       # Generated videos directory ({id}.{model}.mp4)
```

---

## Quick Start

### 1. Environment Setup

Requires `ffmpeg` and `ffprobe` in `PATH`.

```bash
# Option A: core pip dependencies
pip install -r HAVE/envs/requirements.txt

# Option B: conda environment
conda env create -f HAVE/envs/environment.yml
conda activate HAVE

# Additional dependencies for Agent
pip install openai python-dotenv pyyaml
```

### 2. Configure API Keys

```bash
cp Agent/.env.example Agent/.env
```

Edit `Agent/.env` and fill in your credentials (never commit `.env`):

```bash
# Required for Agent (Qwen-Plus & Qwen3-Omni-Flash via DashScope OpenAI-compatible API)
DASHSCOPE_API_KEY=your_dashscope_api_key_here

# Required for LLM/VLM-based HAVE dimensions & Condition Consistency get_text.py
HAVE_LLM_API_KEY=your_llm_api_key_here
HAVE_LLM_BASE_URL=your_openai_compatible_base_url
HAVE_LLM_MODEL=gemini-2.5-pro
```

If running standalone HAVE LLM/VLM scripts directly, either export `HAVE_LLM_API_KEY` / `HAVE_LLM_BASE_URL` or pass `--llm_api_key` / `--llm_base_url` via CLI.

### 3. Download Pretrained Model Weights

```bash
cd HAVE
python download_load_model.py
```

For gated HuggingFace models (e.g., `pyannote/speaker-diarization-3.1`), export `HF_TOKEN` before running.

### 4. Run Evaluation

- **Standalone HAVE evaluators**: See [HAVE/README.md](HAVE/README.md) for per-dimension execution and shot detection instructions.
- **Adaptive Evaluation Agent** (recommended): See [Agent/README.md](Agent/README.md) for single-video and batch JSONL evaluation:

```bash
export PYTHONPATH=$PWD

# Single video
python -m Agent.core.orchestrator \
  --video videos/1.kling_3_0.mp4 \
  --prompt '<your prompt>'

# Batch evaluation
python -m Agent.dataset.get_inputjsonl --model kling_3_0
python -m Agent.core.orchestrator --jsonl Agent/inputs.jsonl
```

---

## Citation

If you find HAVE useful in your research, please cite our paper:

```bibtex
@inproceedings{shang2027have,
  title={HAVE: A Hierarchical and Fine-Grained Evaluation Framework for Text-to-Audio-Visual Generation},
  author={Shang, Chunnan and Yang, Xue and Zhou, Wenjie and Li, Yuanyang and Zhao, Jianshan and Zhang, Pengfei and Lin, En and Li, Haijun and Wang, Longyue and Luo, Weihua and Wang, Gaoang and Wang, Hongwei},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

---

## License

This project is released under the [Apache-2.0 License](../LICENSE).
