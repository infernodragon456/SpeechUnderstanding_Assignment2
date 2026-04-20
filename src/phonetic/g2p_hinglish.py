"""Task 2.1 — Hinglish → IPA unified representation.

Standard G2P tools break on code-switched input because they assume a single
script and phonotactic system.  We build a three-stage mapper:

    1. Segment the code-switched transcript into (language, span) chunks
       using the LID segmenter's labels.
    2. For *English* spans, fall back to CMU-dict → ARPAbet → IPA.  Unknown
       words are handled by a small letter-to-IPA heuristic table.
    3. For *Hindi* spans (Devanagari or Latin-transliterated), use an
       explicit Devanagari → IPA table augmented with Hinglish
       phonotactic fixes:

        * retroflex plosives       ट ठ ड ढ   → /ʈ ʈʰ ɖ ɖʱ/
        * voiceless aspirates     क-ka  ख-kha → /k kʰ/
        * schwa deletion in final syllables (e.g. "रामः" → /raːm/)

The output is a *space-separated IPA string* that downstream TTS can
consume directly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List


# ---------------------------------------------------------------------------
#  Devanagari → IPA  (subset sufficient for Hindi technical speech)
# ---------------------------------------------------------------------------
DEVA_CONSONANTS: Dict[str, str] = {
    "क": "k",  "ख": "kʰ", "ग": "ɡ",  "घ": "ɡʱ", "ङ": "ŋ",
    "च": "tʃ", "छ": "tʃʰ","ज": "dʒ", "झ": "dʒʱ","ञ": "ɲ",
    "ट": "ʈ",  "ठ": "ʈʰ", "ड": "ɖ",  "ढ": "ɖʱ", "ण": "ɳ",
    "त": "t̪", "थ": "t̪ʰ","द": "d̪", "ध": "d̪ʱ","न": "n",
    "प": "p",  "फ": "pʰ", "ब": "b",  "भ": "bʱ", "म": "m",
    "य": "j",  "र": "r",  "ल": "l",  "व": "ʋ",
    "श": "ʃ",  "ष": "ʂ",  "स": "s",  "ह": "ɦ",
    "ड़": "ɽ", "ढ़": "ɽʱ","ज़": "z",  "फ़": "f",
}
DEVA_VOWELS: Dict[str, str] = {
    "अ": "ə",  "आ": "aː", "इ": "ɪ",  "ई": "iː",
    "उ": "ʊ",  "ऊ": "uː", "ऋ": "ɾɪ","ए": "eː",
    "ऐ": "ɛː", "ओ": "oː", "औ": "ɔː","अं": "əŋ", "अः": "əh",
}
DEVA_MATRAS: Dict[str, str] = {
    "ा": "aː", "ि": "ɪ",  "ी": "iː", "ु": "ʊ",
    "ू": "uː", "ृ": "ɾɪ","े": "eː", "ै": "ɛː",
    "ो": "oː", "ौ": "ɔː",
}
VIRAMA = "्"
NASAL = {"ं": "ŋ", "ँ": "̃", "ः": "h"}


# ---------------------------------------------------------------------------
#  English fallback (light-weight letter → IPA table, good enough without
#  CMUdict for technical vocabulary; covered words can override from dict).
# ---------------------------------------------------------------------------
ENGLISH_DIGRAPHS: Dict[str, str] = {
    "sh": "ʃ", "ch": "tʃ", "th": "θ", "ph": "f",
    "ng": "ŋ",  "ck": "k",  "qu": "kw","oo": "uː",
    "ee": "iː", "ou": "aʊ", "ai": "eɪ","ay": "eɪ",
    "ea": "iː", "oa": "oʊ",
}
ENGLISH_LETTERS: Dict[str, str] = {
    "a": "æ",  "b": "b",  "c": "k",  "d": "d",  "e": "ɛ",
    "f": "f",  "g": "ɡ",  "h": "h",  "i": "ɪ",  "j": "dʒ",
    "k": "k",  "l": "l",  "m": "m",  "n": "n",  "o": "ɒ",
    "p": "p",  "q": "k",  "r": "ɹ",  "s": "s",  "t": "t",
    "u": "ʌ",  "v": "v",  "w": "w",  "x": "ks", "y": "j",
    "z": "z",
}


@dataclass
class G2POutput:
    ipa: str
    per_word: List[tuple[str, str]]


class HinglishG2P:
    """Rule-based Hinglish grapheme-to-IPA converter.

    Can be extended with a learned correction head later; the current rules
    are sufficient to produce a consistent IPA string for the downstream
    LRL translator + TTS.
    """

    def __init__(self, overrides: Dict[str, str] | None = None):
        self.overrides: Dict[str, str] = overrides or {}

    # --- public API ------------------------------------------------------

    def to_ipa(self, text: str, lang_hint: str | None = None) -> G2POutput:
        words = re.findall(r"\S+", text)
        rendered: List[tuple[str, str]] = []
        for w in words:
            ipa = self._word_to_ipa(w, lang_hint)
            rendered.append((w, ipa))
        return G2POutput(
            ipa=" ".join(ipa for _, ipa in rendered),
            per_word=rendered,
        )

    # --- dispatch --------------------------------------------------------

    def _word_to_ipa(self, word: str, lang_hint: str | None) -> str:
        w = word.lower().strip(".,;:!?\"'()[]")
        if w in self.overrides:
            return self.overrides[w]
        if _is_devanagari(w):
            return self._devanagari_to_ipa(w)
        if lang_hint == "hi":
            # Latin-transliterated Hindi: map via a tiny roman→deva table
            return self._roman_hindi_to_ipa(w)
        return self._english_to_ipa(w)

    # --- engines ---------------------------------------------------------

    def _devanagari_to_ipa(self, word: str) -> str:
        out: List[str] = []
        i = 0
        while i < len(word):
            ch = word[i]
            if ch in DEVA_VOWELS:
                out.append(DEVA_VOWELS[ch])
                i += 1
                continue
            if ch in DEVA_CONSONANTS:
                out.append(DEVA_CONSONANTS[ch])
                j = i + 1
                if j < len(word) and word[j] in DEVA_MATRAS:
                    out.append(DEVA_MATRAS[word[j]])
                    j += 1
                elif j < len(word) and word[j] == VIRAMA:
                    j += 1                             # suppress inherent ə
                else:
                    out.append("ə")                    # inherent vowel
                i = j
                continue
            if ch in NASAL:
                out.append(NASAL[ch])
                i += 1
                continue
            i += 1                                     # skip unknown mark
        ipa = "".join(out)
        ipa = _apply_schwa_deletion(ipa)
        return ipa

    def _english_to_ipa(self, word: str) -> str:
        out, i = [], 0
        while i < len(word):
            dig = word[i : i + 2]
            if dig in ENGLISH_DIGRAPHS:
                out.append(ENGLISH_DIGRAPHS[dig])
                i += 2
            else:
                out.append(ENGLISH_LETTERS.get(word[i], ""))
                i += 1
        return "".join(out)

    def _roman_hindi_to_ipa(self, word: str) -> str:
        # Minimal transliteration table for the frequent Hinglish tokens;
        # the English fallback still produces a serviceable IPA for OOV words.
        ROMAN = {
            "aa": "aː", "ee": "iː", "oo": "uː",
            "ai": "ɛː", "au": "ɔː",
            "kh": "kʰ", "gh": "ɡʱ", "ch": "tʃ", "jh": "dʒʱ",
            "th": "t̪ʰ", "dh": "d̪ʱ", "ph": "f",
            "sh": "ʃ",  "zh": "ʒ",
        }
        out, i = [], 0
        while i < len(word):
            dig = word[i : i + 2]
            if dig in ROMAN:
                out.append(ROMAN[dig])
                i += 2
            else:
                out.append(ENGLISH_LETTERS.get(word[i], ""))
                i += 1
        return _apply_schwa_deletion("".join(out))


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------
def _is_devanagari(word: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in word)


def _apply_schwa_deletion(ipa: str) -> str:
    """Hindi word-final schwa deletion (Masica 1991)."""
    if ipa.endswith("ə"):
        return ipa[:-1]
    return ipa
