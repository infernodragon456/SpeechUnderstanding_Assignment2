"""Task 1.3 — classroom denoising via spectral subtraction.

We implement Boll-style spectral subtraction on magnitude STFT with an
oversubtraction factor α and a spectral floor β to suppress musical noise.
The noise PSD is estimated from the first `noise_seconds` of the signal,
which in a classroom recording is usually a brief silence before speech.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torchaudio

from ..config import CFG


def _estimate_noise_psd(
    spec: torch.Tensor, n_frames: int
) -> torch.Tensor:
    """Mean magnitude over the first `n_frames` STFT frames."""
    return spec[..., :n_frames].mean(dim=-1, keepdim=True)


def spectral_subtract(
    wav: torch.Tensor,
    sample_rate: int,
    noise_seconds: float = 0.4,
    alpha: float = 2.0,
    beta: float = 0.02,
) -> torch.Tensor:
    """Return the denoised waveform (same shape as `wav`).

    Args:
        wav: (1, T) or (T,) float tensor in [-1, 1].
        alpha: oversubtraction factor.
        beta:  spectral floor as fraction of noisy magnitude.
    """
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)

    n_fft = CFG.audio.n_fft
    hop = CFG.audio.hop_length
    window = torch.hann_window(n_fft, device=wav.device)

    stft = torch.stft(
        wav, n_fft=n_fft, hop_length=hop, window=window, return_complex=True
    )
    mag, phase = stft.abs(), stft.angle()

    n_noise_frames = max(1, int(noise_seconds * sample_rate / hop))
    noise_mag = _estimate_noise_psd(mag, n_noise_frames)

    clean_mag = mag - alpha * noise_mag
    # Spectral floor prevents negative values / musical noise
    clean_mag = torch.maximum(clean_mag, beta * mag)

    clean_stft = clean_mag * torch.exp(1j * phase)
    out = torch.istft(
        clean_stft, n_fft=n_fft, hop_length=hop,
        window=window, length=wav.shape[-1],
    )
    return out.squeeze(0) if wav.shape[0] == 1 else out


def load_and_denoise(
    path: str | Path, target_sr: int | None = None
) -> Tuple[torch.Tensor, int]:
    """Load `path`, resample to `target_sr` and return denoised waveform."""
    target_sr = target_sr or CFG.audio.sample_rate
    wav, sr = torchaudio.load(str(path))
    wav = wav.mean(dim=0, keepdim=True)        # mono
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    wav = spectral_subtract(wav, sr)
    # Peak-normalise to keep downstream models happy
    peak = wav.abs().max().clamp(min=1e-9)
    wav = wav / peak * 0.95
    return wav, sr
