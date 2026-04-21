# Code-Switched Lecture → LRL Voice-Cloning Pipeline

Speech Understanding — Programming Assignment 2.

End-to-end pipeline that:

1. Denoises a Hinglish (code-switched) classroom lecture.
2. Runs a **frame-level multi-head LID** (English / Hindi).
3. Transcribes with Whisper under **N-gram logit biasing** trained on the course syllabus.
4. Maps the code-switched text to a **unified IPA** string via a custom Hinglish G2P.
5. Translates to a **Low-Resource Language (LRL)** using a hand-curated 500-word technical dictionary.
6. Extracts an **x-vector** speaker embedding from 60 s of the student's voice.
7. Warps prosody (F0 + energy) from the professor onto the clone via **DTW**.
8. Synthesizes the LRL lecture with **Meta MMS-TTS (VITS)** at 22.05 kHz+.
9. Runs an **LFCC anti-spoofing CM** (EER) and **FGSM** adversarial attack on the LID.

## Layout

```
src/
  preprocessing/denoise.py          # Task 1.3 — spectral subtraction
  lid/                              # Task 1.1 — frame-level multi-head LID
  stt/                              # Task 1.2 — N-gram LM + constrained decoding
  phonetic/                         # Task 2.1 / 2.2 — Hinglish G2P + LRL translation
  tts/                              # Task 3.1 / 3.2 / 3.3 — x-vector + DTW + MMS
  spoofing/                         # Task 4.1 — LFCC anti-spoofing
  adversarial/                      # Task 4.2 — FGSM on LID
data/                               # syllabus corpus, lexicons, LRL dictionary
scripts/                            # training / evaluation entry points
pipeline.py                         # end-to-end runner
```

## Quick start

```bash
pip install -r requirements.txt

# Train components (LID + anti-spoofing) once
python scripts/train_lid.py   --data data/lid_manifest.csv
python scripts/train_spoof.py --data data/spoof_manifest.csv

# End-to-end pipeline
python pipeline.py \
  --lecture    audio/original_segment.wav \
  --student    audio/student_voice_ref.wav \
  --out-dir    outputs/
```

Outputs:

- `outputs/transcript.json` — code-switched transcript with per-frame LID labels.
- `outputs/ipa.txt` / `outputs/lrl.txt` — IPA + LRL translation.
- `outputs/output_LRL_cloned.wav` — synthesized lecture (22.05 kHz).
- `outputs/metrics.json` — WER, MCD, LID-F1, EER, FGSM-ε.

## Design notes

- **LID** is frame-level: a 2-layer Bi-GRU over 80-dim log-mel at 10 ms hop with two
  classification heads (frame + utterance) trained jointly; shared trunk keeps the model
  < 1 M params so it fits adversarial-gradient experiments cheaply.
- **N-gram biasing** is implemented as a Whisper `LogitsProcessor` that adds
  `λ · log P_ngram(w | context)` on top of the acoustic logits; `λ` is tuned on a
  dev split.
- **Hinglish G2P** falls back to English CMU → IPA for Latin script and Devanagari →
  IPA via `epitran`, with a hand-written merge layer for Hinglish-specific phones
  (retroflex /ʈ ɖ/, schwa deletion).
- **Prosody warping** uses DTW on (F0, energy) with Euclidean cost; the alignment
  path is used to resample the target's duration contour before vocoding.
- **Anti-spoofing** is a small CNN on LFCC deltas trained on `bona-fide vs cloned`
  pairs generated from Part III.

See `implementation_note` and `report` for the full write-up.
