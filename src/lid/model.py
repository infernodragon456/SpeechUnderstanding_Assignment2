"""Task 1.1 — Frame-level multi-head LID model.

Shared Bi-GRU trunk over log-mel features.

Head A: per-frame softmax over {en, hi}  → drives switching-boundary precision.
Head B: utterance-level softmax (mean-pool) → regularises the trunk.

Both heads contribute to the loss; the frame head is evaluated against the
0.85 F1 target and the 200 ms switching-accuracy benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CFG


@dataclass
class FrameLIDOutput:
    frame_logits: torch.Tensor       # (B, T, C)
    utt_logits:   torch.Tensor       # (B, C)


class FrameLID(nn.Module):
    def __init__(
        self,
        n_mels:   int = CFG.audio.n_mels,
        hidden:   int = CFG.lid.hidden,
        n_layers: int = CFG.lid.n_layers,
        n_classes: int = CFG.lid.n_classes,
        dropout:  float = CFG.lid.dropout,
    ):
        super().__init__()
        self.proj_in = nn.Linear(n_mels, hidden)
        self.trunk = nn.GRU(
            hidden, hidden, num_layers=n_layers,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.frame_head = nn.Linear(2 * hidden, n_classes)
        self.utt_head   = nn.Linear(2 * hidden, n_classes)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, log_mel: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> FrameLIDOutput:
        """log_mel: (B, T, M)  lengths: (B,) valid frame counts."""
        x = self.proj_in(log_mel)
        x, _ = self.trunk(x)
        x = self.drop(x)

        frame_logits = self.frame_head(x)             # (B, T, C)

        if lengths is not None:
            mask = (
                torch.arange(x.size(1), device=x.device)[None, :]
                < lengths[:, None]
            ).unsqueeze(-1).float()
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = x.mean(dim=1)

        utt_logits = self.utt_head(pooled)            # (B, C)
        return FrameLIDOutput(frame_logits, utt_logits)

    # ----- loss ---------------------------------------------------------

    @staticmethod
    def loss(
        out: FrameLIDOutput,
        frame_labels: torch.Tensor,                   # (B, T) long in [-1, C)
        utt_labels:   torch.Tensor,                   # (B,)   long
        w_frame: float = CFG.lid.frame_loss_weight,
        w_utt:   float = CFG.lid.utt_loss_weight,
    ) -> torch.Tensor:
        b, t, c = out.frame_logits.shape
        frame_loss = F.cross_entropy(
            out.frame_logits.reshape(b * t, c),
            frame_labels.reshape(b * t),
            ignore_index=-1,
        )
        utt_loss = F.cross_entropy(out.utt_logits, utt_labels)
        return w_frame * frame_loss + w_utt * utt_loss
