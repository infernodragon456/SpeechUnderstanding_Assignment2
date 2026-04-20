"""Task 3.1 — x-vector speaker embedding.

Uses SpeechBrain's pretrained TDNN x-vector extractor (`spkrec-xvect-voxceleb`)
because it is the canonical 512-dim d-/x-vector speaker model for zero-shot
cloning and is directly compatible with YourTTS / FreeVC conditioning.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
import torchaudio

from ..config import CFG


@lru_cache(maxsize=1)
def _encoder():
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(
        source=CFG.tts.xvector_model,
        savedir="pretrained_models/spkrec-xvect-voxceleb",
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )


def extract_xvector(
    wav_path: str | Path,
    expected_seconds: float = 60.0,
    tolerance: float = 2.0,
) -> torch.Tensor:
    """Return a (512,) float tensor speaker embedding."""
    wav, sr = torchaudio.load(str(wav_path))
    if sr != 16_000:
        wav = torchaudio.functional.resample(wav, sr, 16_000)
    wav = wav.mean(dim=0, keepdim=True)

    duration = wav.shape[-1] / 16_000
    if abs(duration - expected_seconds) > tolerance:
        print(
            f"[warn] student reference is {duration:.1f}s, "
            f"expected {expected_seconds:.0f}s ±{tolerance:.0f}s."
        )

    emb = _encoder().encode_batch(wav).squeeze()
    return emb.detach().cpu()
