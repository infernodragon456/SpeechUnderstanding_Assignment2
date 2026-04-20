"""Inference helpers: per-frame LID and switch-boundary extraction.

The switching-accuracy metric requires ≤ 200 ms timestamp precision between
predicted and reference language changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch

from ..config import CFG
from .features import frame_times, log_mel
from .model import FrameLID

LANG_NAMES = ["en", "hi"]


@dataclass
class Segment:
    start: float
    end: float
    lang: str


class LIDInference:
    def __init__(
        self,
        ckpt: str | Path | None = None,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = FrameLID().to(self.device).eval()
        if ckpt and Path(ckpt).exists():
            self.model.load_state_dict(
                torch.load(ckpt, map_location=self.device)
            )

    @torch.no_grad()
    def frame_predict(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (T,) or (1, T) → (F,) int64 labels."""
        mel = log_mel(wav.to(self.device))
        logits = self.model(mel).frame_logits
        return logits.argmax(-1).squeeze(0).cpu()

    def segment(
        self,
        wav: torch.Tensor,
        min_segment_s: float = 0.20,       # 200 ms — matches rubric
    ) -> List[Segment]:
        """Collapse frame labels into language segments."""
        labels = self.frame_predict(wav).tolist()
        times = frame_times(len(labels)).tolist()

        segments: List[Segment] = []
        start_idx, cur = 0, labels[0]
        for i, lab in enumerate(labels[1:], start=1):
            if lab != cur:
                _maybe_emit(segments, times, start_idx, i, cur, min_segment_s)
                start_idx, cur = i, lab
        _maybe_emit(segments, times, start_idx, len(labels), cur, min_segment_s)
        return _merge_adjacent(segments)


def _maybe_emit(
    segs: List[Segment],
    times: list[float],
    start: int,
    end: int,
    lang: int,
    min_s: float,
) -> None:
    t0 = times[start]
    t1 = times[end - 1]
    if t1 - t0 < min_s and segs:
        # Absorb too-short segments into the previous one
        segs[-1] = Segment(segs[-1].start, t1, segs[-1].lang)
    else:
        segs.append(Segment(t0, t1, LANG_NAMES[lang]))


def _merge_adjacent(segs: List[Segment]) -> List[Segment]:
    out: List[Segment] = []
    for s in segs:
        if out and out[-1].lang == s.lang:
            out[-1] = Segment(out[-1].start, s.end, s.lang)
        else:
            out.append(s)
    return out


def switching_timestamp_error(
    pred: List[Segment], ref: List[Segment]
) -> Tuple[float, float]:
    """Mean and max absolute error (s) between matched switch timestamps."""
    pred_t = [s.end for s in pred[:-1]]
    ref_t = [s.end for s in ref[:-1]]
    if not pred_t or not ref_t:
        return 0.0, 0.0
    errs = []
    for r in ref_t:
        errs.append(min(abs(r - p) for p in pred_t))
    return float(sum(errs) / len(errs)), float(max(errs))
