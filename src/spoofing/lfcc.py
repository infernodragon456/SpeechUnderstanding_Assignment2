"""Task 4.1 — LFCC feature extraction with Δ and ΔΔ.

Linear Frequency Cepstral Coefficients are the standard counter-measure
feature for synthetic-speech detection (ASVspoof baselines).  We stack
(LFCC, Δ, ΔΔ) to expose fine-grained spectral dynamics.
"""
from __future__ import annotations

import torch
import torchaudio.transforms as T

from ..config import CFG


_LFCC = T.LFCC(
    sample_rate=CFG.audio.sample_rate,
    n_filter=CFG.spoof.n_filter,
    n_lfcc=CFG.spoof.n_lfcc,
    speckwargs={
        "n_fft": CFG.audio.n_fft,
        "hop_length": CFG.audio.hop_length,
        "win_length": CFG.audio.win_length,
        "center": False,
    },
)
_DELTA = T.ComputeDeltas()


def lfcc_features(wav: torch.Tensor) -> torch.Tensor:
    """(B, T) or (T,) → (B, 3·n_lfcc, F)."""
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    dev = wav.device
    lfcc = _LFCC.to(dev)(wav)                       # (B, n_lfcc, F)
    d1 = _DELTA.to(dev)(lfcc)
    d2 = _DELTA.to(dev)(d1)
    return torch.cat([lfcc, d1, d2], dim=1)
