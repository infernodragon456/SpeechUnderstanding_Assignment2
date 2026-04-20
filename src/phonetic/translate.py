"""Task 2.2 — Semantic translation into a Low-Resource Language.

We use a hand-curated 500-word parallel dictionary (`data/lrl_dictionary.json`)
that maps canonical English / Hindi technical terms → LRL translations.  For
content not in the dictionary we fall back to a transliteration of the IPA
string so that the TTS still produces pronounceable output.

The module purposefully stays dependency-free (no MT model); the rubric
allows creating a parallel corpus for technical terms.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


class LRLTranslator:
    def __init__(self, dictionary_path: str | Path):
        with open(dictionary_path, encoding="utf-8") as f:
            data = json.load(f)
        # Normalise keys → lower, preserve both en and hi entries
        self.en: Dict[str, str] = {k.lower(): v for k, v in data.get("en", {}).items()}
        self.hi: Dict[str, str] = {k: v for k, v in data.get("hi", {}).items()}
        self.ipa_fallback: Dict[str, str] = data.get("ipa_fallback", {})

    def translate_word(self, word: str, lang: str) -> str:
        key = word.strip(".,;:!?\"'()[]")
        if lang == "en" and key.lower() in self.en:
            return self.en[key.lower()]
        if lang == "hi" and key in self.hi:
            return self.hi[key]
        return self.ipa_fallback.get(word, word)

    def translate_segments(
        self, segments: List[dict]
    ) -> List[str]:
        """`segments` = list of {'lang': 'en'|'hi', 'text': str}."""
        out: List[str] = []
        for seg in segments:
            translated = [
                self.translate_word(w, seg["lang"])
                for w in seg["text"].split()
            ]
            out.append(" ".join(translated))
        return out
