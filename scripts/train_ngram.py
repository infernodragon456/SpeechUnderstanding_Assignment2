"""Train the Kneser-Ney N-gram LM on the course-syllabus corpus.

Example:
    python scripts/train_ngram.py --corpus data/syllabus_corpus.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stt import train_ngram


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="data/syllabus_corpus.txt")
    p.add_argument("--out",    default="checkpoints/ngram.pkl")
    p.add_argument("--order",  type=int, default=4)
    a = p.parse_args()
    lm = train_ngram(a.corpus, a.out, order=a.order)
    print(f"Trained {a.order}-gram LM, vocab={len(lm.vocab)}, saved → {a.out}")


if __name__ == "__main__":
    main()
