# Videos

This directory stores generated video files for evaluation.

## Naming Convention

```
{id}.{model_name}.mp4
```

- `{id}` — Sequential sample ID (e.g., `1`, `2`, `51`)
- `{model_name}` — Generation model name (e.g., `kling_3_0`, `LTX_2`, `Seedance2`)

### Examples

```
1.kling_3_0.mp4
1.LTX_2.mp4
1.Seedance2.mp4
2.kling_3_0.mp4
51.LTX_2.mp4
```

## Purpose

These videos serve as input to the HAVE evaluation pipeline. Each video's filename is parsed by the evaluation scripts to extract the sample ID and model name for score mapping and reporting.
