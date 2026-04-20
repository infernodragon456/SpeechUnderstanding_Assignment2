"""Dataset for LID training.

Expects a CSV manifest with columns:

    path, utt_label, frame_label_path

where `frame_label_path` is a numpy file (or textual CSV) with one integer
label per 10 ms frame: 0 = English, 1 = Hindi, -1 = ignore (silence / music).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ..preprocessing import load_and_denoise
from .features import log_mel


class LIDDataset(Dataset):
    def __init__(self, manifest: str | Path):
        self.rows: List[dict] = []
        with open(manifest, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[idx]
        wav, _ = load_and_denoise(row["path"])
        mel = log_mel(wav).squeeze(0)                 # (T, M)

        frame_labels = torch.from_numpy(
            np.load(row["frame_label_path"])
        ).long()
        # Align lengths defensively (off-by-one STFT artefacts)
        n = min(mel.shape[0], frame_labels.shape[0])
        mel = mel[:n]
        frame_labels = frame_labels[:n]
        return mel, frame_labels, int(row["utt_label"])


def collate(
    batch: list[Tuple[torch.Tensor, torch.Tensor, int]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mels, fl, ul = zip(*batch)
    lengths = torch.tensor([m.shape[0] for m in mels])
    mels = torch.nn.utils.rnn.pad_sequence(mels, batch_first=True)
    fl = torch.nn.utils.rnn.pad_sequence(fl, batch_first=True, padding_value=-1)
    ul = torch.tensor(ul, dtype=torch.long)
    return mels, fl, ul, lengths
