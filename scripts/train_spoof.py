"""Train the LFCC anti-spoofing classifier.

Example:
    python scripts/train_spoof.py --data data/spoof_manifest.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.spoofing import train_spoof


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="checkpoints/spoof.pt")
    a = p.parse_args()
    _, eer = train_spoof(a.data, a.out)
    print(f"Best val EER: {eer:.4f}")


if __name__ == "__main__":
    main()
