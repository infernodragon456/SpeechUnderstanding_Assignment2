"""Evaluate WER per language from a transcript.json and a reference file.

reference.json is a list of {start, end, lang, text} (gold transcripts);
transcript.json is the pipeline's output.  WER is computed per language.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _wer(ref: str, hyp: str) -> float:
    ref_w, hyp_w = ref.split(), hyp.split()
    n, m = len(ref_w), len(hyp_w)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_w[i - 1] == hyp_w[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m] / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--hyp", required=True)
    a = p.parse_args()

    ref = json.loads(Path(a.ref).read_text(encoding="utf-8"))
    hyp = json.loads(Path(a.hyp).read_text(encoding="utf-8"))
    n = min(len(ref), len(hyp))

    per_lang: dict[str, list[float]] = {}
    for r, h in zip(ref[:n], hyp[:n]):
        per_lang.setdefault(r["lang"], []).append(_wer(r["text"], h["text"]))

    for lang, vals in per_lang.items():
        print(f"{lang}: WER = {sum(vals) / len(vals):.3f}  (n={len(vals)})")


if __name__ == "__main__":
    main()
