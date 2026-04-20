"""Train the frame-level LID model.

Example:
    python scripts/train_lid.py --data data/lid_manifest.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.lid.train import train_lid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="checkpoints/lid.pt")
    a = p.parse_args()
    _, f1 = train_lid(a.data, a.out)
    print(f"Best val frame-F1: {f1:.4f}")


if __name__ == "__main__":
    main()
