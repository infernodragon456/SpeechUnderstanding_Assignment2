"""Task 1.2 — custom N-gram language model trained on the syllabus corpus.

Implements Kneser-Ney smoothing from scratch (no KenLM dependency) so that
the biasing stays reproducible and inspectable.  The LM operates at the
*word-piece* level to align cleanly with Whisper's tokenizer.

Mathematical formulation (repeated in the report):

    P_KN(w_i | w_{i-n+1}^{i-1}) =
        max(c(w_{i-n+1}^i) - D, 0) / c(w_{i-n+1}^{i-1})
        + λ(w_{i-n+1}^{i-1}) · P_KN(w_i | w_{i-n+2}^{i-1})

with D = 0.75 and λ(·) the back-off mass.
"""
from __future__ import annotations

import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, List, Sequence


_TOKEN = re.compile(r"[\w']+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


class KneserNeyNGram:
    """Modified Kneser-Ney smoothed N-gram LM."""

    def __init__(self, order: int = 4, discount: float = 0.75):
        self.order = order
        self.D = discount
        self.ngrams: List[Counter] = [Counter() for _ in range(order)]
        self.continuations: dict[tuple, set] = defaultdict(set)
        self.vocab: set[str] = set()

    def fit(self, corpus: Iterable[str]) -> "KneserNeyNGram":
        for line in corpus:
            toks = ["<s>"] + tokenize(line) + ["</s>"]
            self.vocab.update(toks)
            for n in range(1, self.order + 1):
                for i in range(len(toks) - n + 1):
                    ng = tuple(toks[i : i + n])
                    self.ngrams[n - 1][ng] += 1
                    if n >= 2:
                        self.continuations[ng[1:]].add(ng[0])
        return self

    # --- probability -----------------------------------------------------

    def logprob(self, context: Sequence[str], word: str) -> float:
        """log P_KN(word | context).  `context` may be shorter than order-1."""
        context = tuple(context[-(self.order - 1) :])
        return math.log(max(self._p(context, word), 1e-12))

    def _p(self, context: tuple, word: str) -> float:
        n = len(context) + 1
        if n == 1:
            # Unigram → continuation probability
            numer = len(self.continuations.get((word,), set()))
            denom = sum(
                len(v) for v in self.continuations.values()
            ) or len(self.vocab)
            return numer / max(denom, 1)
        higher = self.ngrams[n - 1][context + (word,)]
        lower  = self.ngrams[n - 2][context]
        if lower == 0:
            return self._p(context[1:], word)
        discounted = max(higher - self.D, 0) / lower
        # Back-off weight = (D · # of unique continuations) / lower
        n_unique = sum(1 for ng in self.ngrams[n - 1] if ng[:-1] == context)
        lam = self.D * n_unique / lower
        return discounted + lam * self._p(context[1:], word)

    # --- I/O -------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "KneserNeyNGram":
        with open(path, "rb") as f:
            return pickle.load(f)


def train_ngram(
    corpus_path: str | Path,
    out_path: str | Path,
    order: int = 4,
) -> KneserNeyNGram:
    text = Path(corpus_path).read_text(encoding="utf-8").splitlines()
    lm = KneserNeyNGram(order=order).fit(text)
    lm.save(out_path)
    return lm
