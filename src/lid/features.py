"""Log-mel features shared by LID training and inference."""
from __future__ import annotations

import torch
import torchaudio

from ..config import CFG


_MEL = torchaudio.transforms.MelSpectrogram(
    sample_rate=CFG.audio.sample_rate,
    n_fft=CFG.audio.n_fft,
    hop_length=CFG.audio.hop_length,
    win_length=CFG.audio.win_length,
    n_mels=CFG.audio.n_mels,
    f_min=CFG.audio.f_min,
    f_max=CFG.audio.f_max,
    power=2.0,
)


def log_mel(wav: torch.Tensor) -> torch.Tensor:
    """(B, T) or (T,) waveform → (B, F, M) log-mel (M = n_mels)."""
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    mel = _MEL.to(wav.device)(wav)                # (B, M, F)
    mel = torch.log(mel + 1e-6)
    return mel.transpose(1, 2)                    # (B, F, M)


def frame_times(n_frames: int) -> torch.Tensor:
    """Return centre-time (seconds) of each STFT frame."""
    hop_s = CFG.audio.hop_length / CFG.audio.sample_rate
    return torch.arange(n_frames) * hop_s
