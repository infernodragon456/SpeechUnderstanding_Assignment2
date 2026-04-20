"""Code-switched transcription using Whisper + N-gram biasing + LID segments."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch
from transformers import (
    AutoProcessor, WhisperForConditionalGeneration, LogitsProcessorList,
)

from ..config import CFG
from ..lid.infer import Segment
from .constrained_decode import NGramBiasProcessor
from .ngram_lm import KneserNeyNGram


@dataclass
class TranscribedSegment:
    start: float
    end:   float
    lang:  str
    text:  str


_LANG_TOKEN = {"en": "<|en|>", "hi": "<|hi|>"}


class CodeSwitchedTranscriber:
    def __init__(
        self,
        lm_path: str | Path,
        model_name: str = CFG.stt.whisper_model,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_name
        ).to(self.device)
        self.model.eval()

        self.lm = KneserNeyNGram.load(lm_path)
        self.bias = NGramBiasProcessor(
            self.processor.tokenizer, self.lm, lam=CFG.stt.lm_bias_lambda,
        )

    @torch.no_grad()
    def transcribe(
        self,
        wav: torch.Tensor,
        sr: int,
        segments: List[Segment],
    ) -> List[TranscribedSegment]:
        out: List[TranscribedSegment] = []
        for seg in segments:
            i0, i1 = int(seg.start * sr), int(seg.end * sr)
            clip = wav[..., i0:i1]
            if clip.numel() == 0:
                continue
            out.append(self._decode_segment(clip, sr, seg))
        return out

    def _decode_segment(
        self, clip: torch.Tensor, sr: int, seg: Segment,
    ) -> TranscribedSegment:
        inputs = self.processor(
            clip.squeeze().cpu().numpy(),
            sampling_rate=sr, return_tensors="pt",
        ).to(self.device)

        forced_ids = self.processor.get_decoder_prompt_ids(
            language=seg.lang, task="transcribe",
        )
        gen = self.model.generate(
            **inputs,
            forced_decoder_ids=forced_ids,
            logits_processor=LogitsProcessorList([self.bias]),
            num_beams=CFG.stt.beam_size,
            max_new_tokens=256,
        )
        text = self.processor.batch_decode(gen, skip_special_tokens=True)[0]
        return TranscribedSegment(seg.start, seg.end, seg.lang, text.strip())
