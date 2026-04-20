"""Task 1.2 — custom Whisper LogitsProcessor that biases generation towards
technical terms from the course syllabus.

For every partial hypothesis we decode the last *k* tokens into text, strip
to the trailing words, and add  λ · log P_ngram(w | context)  to the logit
of every first-piece token that begins a candidate word.  This is a
token-level approximation of word-level N-gram biasing (cf. Shallow-Fusion
for neural ASR) that doesn't require aligning word boundaries with BPE.
"""
from __future__ import annotations

from typing import List

import torch
from transformers import LogitsProcessor, PreTrainedTokenizerBase

from .ngram_lm import KneserNeyNGram, tokenize


class NGramBiasProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        lm: KneserNeyNGram,
        lam: float = 2.5,
        top_k_bias: int = 200,
    ):
        self.tok = tokenizer
        self.lm = lm
        self.lam = lam
        self.top_k_bias = top_k_bias

        # Pre-compute first-piece token ids for every LM vocab word.
        # Using `add_prefix_space=True`-style leading space so pieces match
        # mid-sentence continuations (important for BPE tokenizers).
        self._first_piece: dict[int, str] = {}
        for word in lm.vocab:
            if word in {"<s>", "</s>"}:
                continue
            ids = tokenizer.encode(" " + word, add_special_tokens=False)
            if ids:
                self._first_piece.setdefault(ids[0], word)

        self._piece_ids = torch.tensor(
            sorted(self._first_piece.keys()), dtype=torch.long
        )

    def __call__(
        self,
        input_ids: torch.LongTensor,     # (B, T)
        scores:    torch.FloatTensor,    # (B, V)
    ) -> torch.FloatTensor:
        bias = torch.zeros_like(scores)
        for b in range(input_ids.size(0)):
            context_text = self.tok.decode(
                input_ids[b].tolist(), skip_special_tokens=True
            )
            context = tokenize(context_text)[-(self.lm.order - 1) :]

            # Only bias the top-k acoustic candidates for speed.
            top_ids = scores[b].topk(self.top_k_bias).indices.tolist()
            for tid in top_ids:
                word = self._first_piece.get(tid)
                if word is None:
                    continue
                bias[b, tid] = self.lam * self.lm.logprob(context, word)

        return scores + bias
