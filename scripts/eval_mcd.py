"""Mel-Cepstral Distortion (MCD) between two wav files.

Implements the classical MCD-DTW formulation:

    MCD = 10/ln10 · sqrt( 2 · Σ_{k=1..K} (c_k^ref - c_k^hyp)^2 )

averaged over aligned frames (DTW over MFCC_{1:K}).  Pass criterion for
the rubric is MCD < 8.0 between the synthesized LRL and the reference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tts.prosody_dtw import _dtw_path          # reuse DTW


MFCC = T.MFCC(sample_rate=16_000, n_mfcc=25)


def _mfcc(path: str) -> np.ndarray:
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0, keepdim=True)
    if sr != 16_000:
        wav = torchaudio.functional.resample(wav, sr, 16_000)
    m = MFCC(wav).squeeze(0).numpy()               # (n_mfcc, T)
    return m[1:].T                                  # drop c0 → (T, K)


def mcd(ref_path: str, hyp_path: str) -> float:
    r, h = _mfcc(ref_path), _mfcc(hyp_path)
    # DTW on summed coefficient distance
    r_s = r.sum(axis=1); h_s = h.sum(axis=1)
    band = max(50, int(0.2 * max(len(r_s), len(h_s))))
    path = _dtw_path(r_s, h_s, band)

    const = 10.0 / np.log(10.0) * np.sqrt(2.0)
    dists = [
        np.linalg.norm(r[i] - h[j]) for i, j in path
        if i < len(r) and j < len(h)
    ]
    return const * float(np.mean(dists))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--hyp", required=True)
    a = p.parse_args()
    print(f"MCD = {mcd(a.ref, a.hyp):.3f}")


if __name__ == "__main__":
    main()
