"""Task 4.1 — Countermeasure classifier (bona-fide vs spoof) and EER.

A compact 2-D CNN over LFCC+Δ+ΔΔ features; enough capacity to fit the
small student-generated dataset and keep the write-up self-contained.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

from ..config import CFG
from ..preprocessing import load_and_denoise
from .lfcc import lfcc_features


# ---------------------------------------------------------------------------
#  Model
# ---------------------------------------------------------------------------
class SpoofClassifier(nn.Module):
    def __init__(
        self,
        in_ch: int = 3 * CFG.spoof.n_lfcc,
        hidden: int = CFG.spoof.hidden,
        n_classes: int = 2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        # feats: (B, C, T) with C = 3·n_lfcc
        h = self.net(feats).squeeze(-1)
        return self.head(h)


# ---------------------------------------------------------------------------
#  Dataset
# ---------------------------------------------------------------------------
@dataclass
class _Row:
    path: str
    label: int          # 0 = bona fide, 1 = spoof


class SpoofDataset(Dataset):
    def __init__(self, manifest: str | Path):
        self.rows: List[_Row] = []
        with open(manifest, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.rows.append(_Row(r["path"], int(r["label"])))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        r = self.rows[idx]
        wav, _ = load_and_denoise(r.path)
        feats = lfcc_features(wav).squeeze(0)       # (C, T)
        return feats, r.label


def _collate(batch):
    feats, labels = zip(*batch)
    lens = [f.shape[1] for f in feats]
    T_max = max(lens)
    padded = torch.zeros(len(feats), feats[0].shape[0], T_max)
    for i, f in enumerate(feats):
        padded[i, :, : f.shape[1]] = f
    return padded, torch.tensor(labels, dtype=torch.long)


# ---------------------------------------------------------------------------
#  EER
# ---------------------------------------------------------------------------
def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Equal Error Rate from binary scores (higher = spoof)."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2)


# ---------------------------------------------------------------------------
#  Training
# ---------------------------------------------------------------------------
def train_spoof(
    manifest: str | Path,
    out_path: str | Path = "checkpoints/spoof.pt",
    device: str | None = None,
) -> Tuple[SpoofClassifier, float]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = SpoofDataset(manifest)
    n_val = max(1, int(0.2 * len(ds)))
    tr, va = random_split(ds, [len(ds) - n_val, n_val])

    tr_dl = DataLoader(
        tr, batch_size=CFG.spoof.batch_size,
        shuffle=True, collate_fn=_collate,
    )
    va_dl = DataLoader(
        va, batch_size=CFG.spoof.batch_size,
        shuffle=False, collate_fn=_collate,
    )

    model = SpoofClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.spoof.lr)

    best_eer = 1.0
    for epoch in range(CFG.spoof.epochs):
        model.train()
        for feats, y in tr_dl:
            feats, y = feats.to(device), y.to(device)
            logits = model(feats)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        eer = _eval_eer(model, va_dl, device)
        print(f"[epoch {epoch}] val EER = {eer:.4f}")
        if eer < best_eer:
            best_eer = eer
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out_path)

    return model, best_eer


@torch.no_grad()
def _eval_eer(model: SpoofClassifier, dl: DataLoader, device: str) -> float:
    model.eval()
    scores, labels = [], []
    for feats, y in dl:
        feats = feats.to(device)
        p = torch.softmax(model(feats), dim=-1)[:, 1]
        scores.append(p.cpu().numpy())
        labels.append(y.numpy())
    return compute_eer(np.concatenate(scores), np.concatenate(labels))
