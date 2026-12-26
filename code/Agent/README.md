# HAVE Agent

HAVE Agent runs sample-adaptive evaluation on top of the local `HAVE/` evaluators.
It prepares per-run inputs under `Agent/runs/<timestamp>/`, selects applicable dimensions, invokes the corresponding HAVE evaluation scripts (supporting `v1`/`v2` variants on dual-version dimensions), runs Min-Max normalization over meaningful numerical scores, collects raw and normalized scores, and writes a final diagnostic report.

> For an overview of the complete framework methodology and Citation, see the root [README.md](../../README.md).

---

## Project Structure

```
code/
├── HAVE/                                     # 25-dimension HAVE evaluators & normalization
│   ├── Prompt/
│   │   └── id_prompt.csv                     # required for reference generation
│   ├── Condition Consistency/
│   │   ├── Text-Audio Consistency/get_text.py
│   │   ├── Text-Video Consistency/get_text.py
│   │   └── Text-Video Style Consistency/get_text.py
│   └── ...
├── Agent/
│   ├── .env.example                          # environment template
│   ├── .env                                  # local keys, gitignored
│   ├── config.yaml                           # Agent config and HAVE path
│   ├── core/orchestrator.py                  # main CLI
│   ├── dataset/get_inputjsonl.py             # build inputs.jsonl for batch runs
│   ├── tools/                                # Agent tools and HAVE script adapters
│   └── runs/<timestamp>/                     # Agent outputs
```

## Quick Start

### Step 0: Prepare HAVE

Run Agent in the same environment where HAVE can run. Before starting Agent, make sure the original HAVE dependencies, model weights, videos, and required system tools are ready.

### Step 1: Pre-generate Reference

The Condition Consistency dimensions need text references generated from HAVE prompts. First make sure this file exists:

```bash
HAVE/Prompt/id_prompt.csv
```

Expected CSV format:

```csv
id,8s_version,10s_version
1,"[0-4s] ... Audio: ""..."" [4-8s] ...","[0-5s] ... Audio: ""..."" [5-10s] ..."
2,"...","..."
```

Then run the HAVE reference scripts:

```bash
cd "HAVE/Condition Consistency/Text-Audio Consistency"
python get_text.py

cd "../Text-Video Consistency"
python get_text.py

cd "../Text-Video Style Consistency"
python get_text.py
```

### Step 2: Install Agent Dependencies

Install the Agent-only packages in the same environment used to run HAVE:

```bash
pip install openai python-dotenv pyyaml
```

### Step 3: Configure Keys

```bash
cd code
cp Agent/.env.example Agent/.env
```

Edit `Agent/.env`:

```bash
DASHSCOPE_API_KEY=your_dashscope_api_key_here
DASHSCOPE_BASE_URL=your_dashscope_base_url_here
HAVE_LLM_API_KEY=your_llm_api_key_here
HAVE_LLM_BASE_URL=your_openai_compatible_base_url_here
HAVE_LLM_MODEL=gemini-2.5-pro
```

`DASHSCOPE_API_KEY` and `DASHSCOPE_BASE_URL` are required by Agent. `HAVE_LLM_API_KEY` and `HAVE_LLM_BASE_URL` (and optionally `HAVE_LLM_MODEL`) are required when running LLM/VLM-based HAVE dimensions.

### Step 4: Run

All commands run from `code/`, which must be on `PYTHONPATH` so that
`python -m Agent.*` resolves. Every relative path below is relative to `code/`:

```bash
cd code
export PYTHONPATH=$PWD
```

#### 4.1 Single video

```bash
python -m Agent.core.orchestrator \
  --video videos/1.kling_3_0.mp4 \
  --prompt '[Studio Lighting] [0-5s] Shot 1: A professional female news anchor stands confidently in front of a digital weather map. Audio: "Welcome back to the evening news. A major storm is approaching." [5-10s] Shot 2: The camera zooms in on her face as she gestures seriously to the red zone. Audio: "Expect heavy rain and strong winds here."'
```

#### 4.2 Batch (JSONL)

First build the input list from `HAVE/Prompt/id_prompt.csv` and the video files:

```bash
python -m Agent.dataset.get_inputjsonl --model kling_3_0
```

This scans `videos/` for `{id}.{model}.mp4`, probes each video with `ffprobe` to
pick the matching 8s / 10s prompt column from `id_prompt.csv`, attaches
`HAVE/Images/{id}.png` as a reference image when one exists, and writes
`Agent/inputs.jsonl`.

Use `--video-dir`, `--image-dir`, `--prompt-csv`, or `--output` to override those
locations; run with `--help` for the full list.

Then run the batch:

```bash
python -m Agent.core.orchestrator --jsonl Agent/inputs.jsonl
```

JSONL format:

```jsonl
{"prompt":"...","video":"videos/1.model.mp4"}
{"prompt":"...","video":"videos/1.model.mp4","image":"HAVE/Images/1.png"}
```

Optional debugging:

```bash
python -m Agent.core.orchestrator --jsonl Agent/inputs.jsonl --only-dims purity lip_synchronization
```

Optional evaluator version selection (`v1` and `v2` versions for `naturalness`, `speech_clarity`, `stability`, `action_consistency`, and `causality_consistency`):

```bash
python -m Agent.core.orchestrator \
  --jsonl Agent/inputs.jsonl \
  --script-version naturalness=v2 stability=v2
```

Optional Min-Max normalization mode for single-sample or tied dimensions (`max == min`):
- `--norm-equal-mode keep` (default): preserve original scores when all valid samples in a dimension share the same score (or for a single sample).
- `--norm-equal-mode normalize`: map tied/single-sample scores to `0.5` (configurable via `norm_equal_value` in `Agent/config.yaml`).

```bash
python -m Agent.core.orchestrator \
  --jsonl Agent/inputs.jsonl \
  --norm-equal-mode normalize
```

Optional baseline comparison:

```bash
python -m Agent.core.orchestrator --jsonl Agent/inputs.jsonl --baseline-scores model_mean_score.csv
```

`model_mean_score.csv` contains model-level mean scores for each dimension:

```csv
dim,score
purity,0.82
text_video_consistency,0.71
speech_clarity,0.66
```

Accepted dimension columns: `dim`, `dimension`, `metric`, `name`.
Accepted score columns: `score`, `mean`, `mean_score`, `value`.

## Output

Each run writes to `Agent/runs/<timestamp>/`:

```
Agent/runs/<timestamp>/
├── inputs.jsonl              # input snapshot
├── recognition.jsonl         # video recognition results
├── selection.jsonl           # dimension selection results
├── plan.json                 # planned dimensions
├── scores.csv                # collected scores (sample_id, dim, variant, raw_score, score, status)
├── comparison.csv            # optional baseline comparison (uses normalized score)
├── report.md                 # final report
├── staging/<dimension>/      # prepared per-dimension inputs
├── raw/<dimension>/          # raw HAVE script outputs (score_batch.txt)
├── raw_norm/<dimension>/     # min-max normalized per-dimension outputs (score_batch.txt)
└── logs/<dimension>.log      # subprocess logs
```
