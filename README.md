# HAVE: A Hierarchical and Fine-Grained Evaluation Framework for Text-to-Audio-Visual Generation

Official implementation of the **AAAI 2027** paper **"HAVE: A Hierarchical and Fine-Grained Evaluation Framework for Text-to-Audio-Visual Generation"**.

## Overview

**HAVE (Hierarchical Audio-Visual Evaluation)** is a general, fine-grained, and sample-adaptive **evaluation framework** for diagnosing Text-to-Audio-Visual (T2AV) generation models on arbitrary generated videos and input conditions.

Existing T2AV evaluation approaches either rely on coarse, entangled proxy metrics or enforce fixed, scenario-specific protocols that apply irrelevant metrics to inapplicable samples. **HAVE** addresses these limitations through two core designs:

1. **Hierarchical 25-Dimension Taxonomy across 4 Domains**: Systematically decouples T2AV generation quality into **Video Quality (5)**, **Audio Quality (5)**, **Audio-Video Consistency (11)**, and **Condition Consistency (4)** so fine-grained failure modes can be isolated rather than averaged away.
2. **Sample-Adaptive Evaluation Agent**: Automatically inspects any input prompt/image condition and generated audio-visual clip, dynamically routes the sample *only* to its applicable dimensions, executes the corresponding evaluators, and synthesizes an interpretable diagnostic report.

![HAVE Framework Overview](fig/1.png)

---

## Framework Methodology

### 1. Hierarchical 25-Dimension Taxonomy
- **Video Quality (5)**: Image Quality, Aesthetic Quality, Background Consistency, Human Identity Consistency, Human Clothes Consistency
- **Audio Quality (5)**: Stability (`v1`/`v2`), Purity, Acoustic Fullness, Naturalness (`v1`/`v2`), Speech Clarity (`v1`/`v2`)
- **Audio-Video Consistency (11)**: Subject Consistency, Action Consistency (`v1`/`v2`), Scene Consistency, Causality Consistency (`v1`/`v2`), Scale Consistency, Spatial Consistency, Atmosphere Consistency, Lip Synchronization, Time Synchronization, Multi-Shot Consistency, Audio-Video Plausibility
- **Condition Consistency (4)**: Text-Video Consistency, Text-Audio Consistency, Text-AV Consistency, Text-Video Style Consistency

### 2. Sample-Adaptive Evaluation Agent (`code/Agent/`)
- **Phase A — Multimodal Recognition & Dimension Routing**: Analyzes visual/acoustic content and input conditions (`text-only` or `image+text`) per sample to select applicable dimensions.
- **Phase B — Automated Execution & Normalization**: Prepares shot boundaries and prompt decompositions on the fly (keeping `HAVE/` read-only), runs selected `v1`/`v2` evaluators, and executes Min-Max score normalization.
- **Phase C — Aggregation & Diagnostic Reporting**: Produces per-sample and per-dimension raw & normalized scores (`scores.csv`), optional baseline delta analysis (`comparison.csv`), and a structured Markdown diagnostic report (`report.md`).

---

## Repository Structure

```text
.
├── fig/                           # Framework architecture diagram
├── code/                          # Core evaluation framework & adaptive agent
│   ├── HAVE/                      # 25-dimension evaluators (v1/v2), shot detection, min-max normalization
│   ├── Agent/                     # Sample-adaptive evaluation agent & end-to-end orchestrator
│   ├── videos/                    # Directory for generated videos to evaluate ({id}.{model}.mp4)
│   └── README.md                  # Detailed framework setup & execution guide
├── data/                          # Sample data (prompts & reference images)
│   ├── sample_data.json           # Sample 8s/10s prompts, image refs, and applicability labels
│   ├── images/                    # Reference images for image+text conditions
│   └── README.md                  # Data format & dimension schema
├── LICENSE                        # Apache-2.0 License
└── README.md                      # This file
```

---

## Getting Started

### 1. Environment & Model Setup

Requires `ffmpeg` and `ffprobe` in `PATH`.

```bash
# Install core HAVE evaluator dependencies
pip install -r code/HAVE/envs/requirements.txt

# Install Adaptive Agent dependencies
pip install openai python-dotenv pyyaml

# Configure API keys (.env is gitignored)
cp code/Agent/.env.example code/Agent/.env
```

Fill in `DASHSCOPE_API_KEY` / `DASHSCOPE_BASE_URL` (for the Adaptive Agent) and `HAVE_LLM_API_KEY` / `HAVE_LLM_BASE_URL` (for MLLM-based evaluators) in `code/Agent/.env`, then download the pretrained evaluator weights:

```bash
cd code/HAVE
python download_load_model.py
```

### 2. Run the Evaluation Framework

#### Option A: Sample-Adaptive Evaluation Agent (Recommended)
Evaluate **any single generated video** or **a batch of videos** end-to-end (see [code/Agent/README.md](code/Agent/README.md)):

```bash
cd code
export PYTHONPATH=$PWD

# Evaluate any single generated video + prompt
python -m Agent.core.orchestrator \
  --video videos/1.kling_3_0.mp4 \
  --prompt '<your generation prompt>'

# Batch evaluation from JSONL (selecting v1/v2 evaluator versions)
python -m Agent.dataset.get_inputjsonl --model kling_3_0
python -m Agent.core.orchestrator \
  --jsonl Agent/inputs.jsonl \
  --script-version naturalness=v2 stability=v2
```

#### Option B: Standalone Dimension Evaluators & Normalization
Run individual `calc_*.py` (`v1`/`v2`) dimension evaluators and `get_max_min_norm.py` directly (see [code/HAVE/README.md](code/HAVE/README.md)).

### 3. Sample Data (`data/`)

The `data/` directory provides sample data examples (including shot-by-shot prompts, reference images, and 25-dimension applicability labels) to illustrate the input format. Researchers and users can directly replace them with their own prompts, reference images, and generated videos to run custom evaluations. See [data/README.md](data/README.md) for the data format specification.

---

## Citation

If you find the HAVE framework useful in your research, please cite our paper:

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
