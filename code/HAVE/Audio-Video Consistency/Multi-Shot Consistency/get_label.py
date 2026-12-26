# inference_utils.py
# -*- coding: utf-8 -*-
from typing import Dict, Union, Optional

import numpy as np
import torch
import librosa


def predict_label(
    model: torch.nn.Module,
    audio: Union[np.ndarray, torch.Tensor],
    idx2label: Dict[int, str],
    sample_rate: int = 16000,
    audio_sr: Optional[int] = None,
    clip_seconds: float = 10.0,
    device: Optional[torch.device] = None,
):
    """
    Input:
      - model: Model with loaded weights ready for direct forward pass (HTSAT etc.)
      - audio: Already loaded audio (np.ndarray shape [T] or torch.Tensor shape [T])
      - idx2label: {class_id(int): label(str)}
      - sample_rate: Target sample rate for inference (default 16k)
      - audio_sr: Current sample rate of audio; if provided and != sample_rate, will resample
      - clip_seconds: Expected clip length for model (AudioSet typically 10s)
      - device: If not provided, automatically inferred from model parameters

    Output:
      - (best_label, best_score, best_class_id)
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    # to numpy float32
    if isinstance(audio, torch.Tensor):
        audio_np = audio.detach().cpu().numpy()
    else:
        audio_np = np.asarray(audio)
    audio_np = audio_np.astype(np.float32)

    # ensure mono: [T]
    if audio_np.ndim == 2:
        # Common case: [channels, T] or [T, channels], simple fallback here
        if audio_np.shape[0] <= 4 and audio_np.shape[1] > audio_np.shape[0]:
            audio_np = np.mean(audio_np, axis=0)
        else:
            audio_np = np.mean(audio_np, axis=1)

    # resample if needed
    if audio_sr is not None and audio_sr != sample_rate:
        audio_np = librosa.resample(audio_np, orig_sr=audio_sr, target_sr=sample_rate)

    clip_len = int(sample_rate * clip_seconds)

    # pad / crop to fixed length (take first clip_seconds seconds)
    if audio_np.shape[0] < clip_len:
        audio_np = np.pad(audio_np, (0, clip_len - audio_np.shape[0]))
    else:
        audio_np = audio_np[:clip_len]

    x = torch.from_numpy(audio_np).float().to(device)  # [T]

    with torch.no_grad():
        out = model(x[None, :], None, True)  # HTSAT commonly uses this signature in repo
        logits = out["clipwise_output"]      # [1, C]
        prob = torch.sigmoid(logits)[0]      # [C]

        best_class_id = int(torch.argmax(prob).item())
        best_score = float(prob[best_class_id].item())
        best_label = idx2label.get(best_class_id, f"class_{best_class_id}")

    return best_label, best_score, best_class_id
