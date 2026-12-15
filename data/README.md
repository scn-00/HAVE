# HAVE Benchmark Sample Data

Sample dataset for evaluating Text-to-Audio-Visual (T2AV) generation models across 25 fine-grained quality dimensions.

> For an overview of the full repository (code, adaptive agent, and citation), see the root [README.md](../README.md).

**Note:** This directory contains **36 sample instances** (30 text-only and 6 text+image conditions) from the 200-instance HAVE benchmark to demonstrate the data format and run end-to-end evaluation examples.

## Supported Tasks

- **Text-to-Video**: `"image": null`
- **Image+Text-to-Video**: `"image": "images/xxx.png"`

## Data Format

```json
{
  "id": 1,
  "text": {
    "prompt_8s": "...",  // Shot-by-shot prompt with audio cues for 8-second generation
    "prompt_10s": "..."  // Extended 10-second version
  },
  "image": null,  // or "images/xxx.png"
  "dimensions": {
    "Time_Synchronization": 1,
    "Lip_Synchronization": 0,
    ...
  }
}
```

**Fields:**
- `id`: Sample identifier
- `text`: Contains `prompt_8s` and `prompt_10s` — shot-by-shot prompts with audio cues for 8-second and 10-second video generation
- `image`: Input image path (null for text-only generation)
- `dimensions`: Binary labels (1: applicable, 0: not applicable) for 25 evaluation criteria

## Evaluation Dimensions

| # | Dimension | # | Dimension |
|---|-----------|---|-----------|
| 1 | Image_Quality | 15 | Scale_Consistency |
| 2 | Aesthetic_Quality | 16 | Spatial_Consistency |
| 3 | Background_Consistency | 17 | Atmosphere_Consistency |
| 4 | Human_Identity | 18 | Lip_Synchronization |
| 5 | Human_Clothes | 19 | Time_Synchronization |
| 6 | Stability | 20 | Multi-Shot_Consistency |
| 7 | Purity | 21 | Audio-Video_Plausibility |
| 8 | Acoustic_Fullness | 22 | Text-Video_Consistency |
| 9 | Naturalness | 23 | Text-Audio_Consistency |
| 10 | Speech_Clarity | 24 | Text-AV_Consistency |
| 11 | Subject_Consistency | 25 | Text-Video_Style_Consistency |
| 12 | Action_Consistency |  |  |
| 13 | Scene_Consistency |  |  |
| 14 | Causality_Consistency |  |  |
