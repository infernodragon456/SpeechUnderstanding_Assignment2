"""Global configuration constants shared across modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"


@dataclass(frozen=True)
class AudioCfg:
    sample_rate: int = 16_000
    tts_sample_rate: int = 22_050
    n_fft: int = 400
    hop_length: int = 160          # 10 ms @ 16 kHz
    win_length: int = 400          # 25 ms
    n_mels: int = 80
    f_min: float = 20.0
    f_max: float = 7_600.0


@dataclass(frozen=True)
class LIDCfg:
    n_classes: int = 2             # {en, hi}
    hidden: int = 128
    n_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 32
    epochs: int = 20
    frame_loss_weight: float = 1.0
    utt_loss_weight: float = 0.3
    # Passing criterion from the rubric
    target_f1: float = 0.85


@dataclass(frozen=True)
class STTCfg:
    whisper_model: str = "openai/whisper-large-v3"
    lm_order: int = 4
    lm_bias_lambda: float = 2.5    # logit-bias strength
    beam_size: int = 5


@dataclass(frozen=True)
class TTSCfg:
    mms_model_en: str = "facebook/mms-tts-eng"
    mms_model_hi: str = "facebook/mms-tts-hin"
    # Pick a LRL checkpoint; Santali = "sat", Maithili = "mai"
    mms_model_lrl: str = "facebook/mms-tts-sat"
    xvector_model: str = "speechbrain/spkrec-xvect-voxceleb"


@dataclass(frozen=True)
class SpoofCfg:
    n_lfcc: int = 20
    n_filter: int = 128
    hidden: int = 64
    lr: float = 1e-3
    batch_size: int = 16
    epochs: int = 15


@dataclass(frozen=True)
class AdvCfg:
    max_eps: float = 0.05
    step: float = 1e-3
    snr_target_db: float = 40.0


@dataclass(frozen=True)
class Cfg:
    audio: AudioCfg = field(default_factory=AudioCfg)
    lid: LIDCfg = field(default_factory=LIDCfg)
    stt: STTCfg = field(default_factory=STTCfg)
    tts: TTSCfg = field(default_factory=TTSCfg)
    spoof: SpoofCfg = field(default_factory=SpoofCfg)
    adv: AdvCfg = field(default_factory=AdvCfg)


CFG = Cfg()
