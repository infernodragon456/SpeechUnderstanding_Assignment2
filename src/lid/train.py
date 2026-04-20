"""Training loop for the frame-level LID.

Run via `scripts/train_lid.py`.  F1 is reported at the frame level to match
the 0.85 pass criterion; switching-boundary timestamps are evaluated in
`evaluate_switching_accuracy`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from ..config import CFG
from .dataset import LIDDataset, collate
from .model import FrameLID


def train_lid(
    manifest: str | Path,
    out_path: str | Path = "checkpoints/lid.pt",
    device: str | None = None,
) -> Tuple[FrameLID, float]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = LIDDataset(manifest)
    n_val = max(1, int(0.1 * len(ds)))
    train, val = random_split(ds, [len(ds) - n_val, n_val])

    train_dl = DataLoader(
        train, batch_size=CFG.lid.batch_size,
        shuffle=True, collate_fn=collate,
    )
    val_dl = DataLoader(
        val, batch_size=CFG.lid.batch_size,
        shuffle=False, collate_fn=collate,
    )

    model = FrameLID().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.lid.lr)

    best_f1 = 0.0
    for epoch in range(CFG.lid.epochs):
        model.train()
        for mels, fl, ul, lengths in tqdm(
            train_dl, desc=f"epoch {epoch}", leave=False
        ):
            mels, fl, ul, lengths = (
                mels.to(device), fl.to(device),
                ul.to(device), lengths.to(device),
            )
            out = model(mels, lengths)
            loss = FrameLID.loss(out, fl, ul)
            opt.zero_grad()
            loss.backward()
            opt.step()

        f1 = _frame_f1(model, val_dl, device)
        print(f"[epoch {epoch}] val frame-F1 = {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out_path)

    return model, best_f1


@torch.no_grad()
def _frame_f1(model: FrameLID, dl: DataLoader, device: str) -> float:
    model.eval()
    y_true, y_pred = [], []
    for mels, fl, _, lengths in dl:
        mels, fl, lengths = mels.to(device), fl.to(device), lengths.to(device)
        out = model(mels, lengths)
        pred = out.frame_logits.argmax(-1)
        mask = fl != -1
        y_true.append(fl[mask].cpu())
        y_pred.append(pred[mask].cpu())
    return f1_score(
        torch.cat(y_true).numpy(), torch.cat(y_pred).numpy(), average="macro"
    )
