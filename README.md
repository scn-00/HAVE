# HAVE (AAAI 2027)

Official code and sample benchmark data for **"HAVE: A Hierarchical and Fine-Grained Evaluation Framework for Text-to-Audio-Visual Generation"**.

> Chunnan Shang¹, Xue Yang², Wenjie Zhou², Yuanyang Li¹, Jianshan Zhao², Pengfei Zhang², En Lin², Haijun Li², Longyue Wang², Weihua Luo², Gaoang Wang¹*, Hongwei Wang¹*  
> ¹Zhejiang University, Hangzhou, China &nbsp;|&nbsp; ²Alibaba Group, Hangzhou, China (*Corresponding authors)

## Introduction

**HAVE (Hierarchical Audio-Visual Evaluation)** is a fine-grained, sample-adaptive evaluation framework for systematic Text-to-Audio-Visual (T2AV) generation diagnosis. Existing T2AV evaluation methods either focus on narrow, scenario-specific protocols or rely on coarse-grained proxy metrics that conflate distinct audio-visual capabilities. HAVE addresses these limitations by decomposing T2AV evaluation into **25 explicit dimensions** across four complementary domains and pairing each dimension with a dedicated, expert-calibrated evaluator.

HAVE consists of three key components:

**(1) Hierarchical 25-Dimension Taxonomy**: Decomposes T2AV quality into four domains—**Video Quality** (5), **Audio Quality** (5), **Audio-Video Consistency** (11), and **Condition Consistency** (4)—isolating specific capabilities that are often entangled under broad metrics.

**(2) Dedicated Evaluators & Expert-Guided Calibration**: Assigns either a task-specific model or a multimodal large language model (MLLM) scorer to each dimension, calibrated against expert human annotations to ensure strong alignment with human perception.

**(3) Sample-Adaptive Evaluation Agent**: Dynamically analyzes each input condition and generated audio-visual sample to select only the applicable dimensions, invokes the corresponding evaluators, and compiles the dimension-level scores into an interpretable diagnostic report highlighting model-specific strengths and weaknesses.

![HAVE Overview](fig/1.png)

## Evaluation Dimensions

- **Video Quality (5)**: Image Quality, Aesthetic Quality, Background Consistency, Human Identity Consistency, Human Clothes Consistency
- **Audio Quality (5)**: Stability, Purity, Acoustic Fullness, Naturalness, Speech Clarity
- **Audio-Video Consistency (11)**: Subject Consistency, Action Consistency, Scene Consistency, Causality Consistency, Scale Consistency, Spatial Consistency, Atmosphere Consistency, Lip Synchronization, Time Synchronization, Multi-Shot Consistency, Audio-Video Plausibility
- **Condition Consistency (4)**: Text-Video Consistency, Text-Audio Consistency, Text-AV Consistency, Text-Video Style Consistency

## Repository Structure

```text
.
├── fig/                           # Paper figures for README
├── code/                          # Evaluation framework & adaptive agent
│   ├── HAVE/                      # 25-dimension evaluators, model loader, shot detection
│   ├── Agent/                     # Sample-adaptive evaluation agent & orchestrator
│   ├── videos/                    # Directory for generated videos ({id}.{model}.mp4)
│   └── README.md                  # Detailed code setup & usage guide
├── data/                          # Sample benchmark data (36 prompts + 6 reference images)
│   ├── dataset.json               # Prompts (8s/10s), image refs, and 25-dim applicability labels
│   ├── images/                    # Reference images for text+image conditions
│   └── README.md                  # Data format & dimension schema
├── LICENSE                        # Apache-2.0 License
└── README.md                      # This file
```

## Getting Started

### 1. Sample Data (`data/`)

The `data/` directory contains **36 example instances** (30 text-only + 6 text-and-image conditions) from the HAVE benchmark, including 8s/10s shot-by-shot prompts, reference images (`data/images/`), and binary applicability labels across all 25 dimensions. See [data/README.md](data/README.md) for the complete schema.

### 2. Environment & API Setup (`code/`)

Requires `ffmpeg` and `ffprobe` in `PATH`.

```bash
# Install core HAVE dependencies
pip install -r code/HAVE/envs/requirements.txt

# Install Agent dependencies
pip install openai python-dotenv pyyaml

# Configure API keys (.env is gitignored)
cp code/Agent/.env.example code/Agent/.env
```

Fill in `DASHSCOPE_API_KEY` (for Agent) and `HAVE_LLM_API_KEY` / `HAVE_LLM_BASE_URL` (for LLM/VLM-based HAVE dimensions) in `code/Agent/.env`, then download pretrained weights:

```bash
cd code/HAVE
python download_load_model.py
```

### 3. Run Evaluation

- **Adaptive Evaluation Agent** (recommended, see [code/Agent/README.md](code/Agent/README.md)):
  ```bash
  cd code
  export PYTHONPATH=$PWD

  # Single video
  python -m Agent.core.orchestrator \
    --video videos/1.kling_3_0.mp4 \
    --prompt '<your prompt>'

  # Batch evaluation
  python -m Agent.dataset.get_inputjsonl --model kling_3_0
  python -m Agent.core.orchestrator --jsonl Agent/inputs.jsonl
  ```
- **Standalone HAVE evaluators**: See [code/HAVE/README.md](code/HAVE/README.md) for running individual dimension scripts.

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

## License

This project is released under the [Apache-2.0 License](LICENSE).
