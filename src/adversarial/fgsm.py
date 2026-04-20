"""Task 4.2 — FGSM on the frame-level LID.

Given a 5-second Hindi segment, craft the smallest ε such that the LID
mis-classifies it as English while keeping SNR(clean, perturbation) ≥ 40 dB.
We sweep ε on a log grid and record the min perturbation that flips the
majority frame prediction.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..config import CFG
from ..lid.features import log_mel
from ..lid.model import FrameLID


@dataclass
class AttackResult:
    epsilon: float
    snr_db:  float
    flipped: bool
    adv_wav: torch.Tensor


def _snr_db(clean: torch.Tensor, noise: torch.Tensor) -> float:
    ps = clean.pow(2).mean().clamp(min=1e-12)
    pn = noise.pow(2).mean().clamp(min=1e-12)
    return float(10.0 * torch.log10(ps / pn))


def fgsm_attack(
    model: FrameLID,
    wav: torch.Tensor,
    target_label: int = 0,             # attack-target: 0 = English
    epsilon: float = 1e-3,
) -> AttackResult:
    """Single FGSM step at the given ε."""
    model.eval()
    wav = wav.clone().detach().requires_grad_(True)

    mel = log_mel(wav)                 # (1, T, M)
    out = model(mel).frame_logits      # (1, T, C)
    # Push every frame toward `target_label`
    target = torch.full(out.shape[:-1], target_label, device=out.device, dtype=torch.long)
    loss = F.cross_entropy(out.reshape(-1, out.size(-1)), target.reshape(-1))
    loss.backward()

    grad_sign = wav.grad.sign()
    adv = (wav - epsilon * grad_sign).detach().clamp(-1.0, 1.0)

    with torch.no_grad():
        adv_pred = model(log_mel(adv)).frame_logits.argmax(-1)
    flipped = bool((adv_pred == target_label).float().mean().item() > 0.5)
    noise = adv - wav.detach()
    return AttackResult(
        epsilon=epsilon,
        snr_db=_snr_db(wav.detach(), noise),
        flipped=flipped,
        adv_wav=adv.squeeze(0).cpu(),
    )


def find_min_epsilon(
    model: FrameLID,
    wav: torch.Tensor,
    target_label: int = 0,
    snr_floor_db: float = CFG.adv.snr_target_db,
    max_eps: float = CFG.adv.max_eps,
    step: float = CFG.adv.step,
) -> AttackResult:
    """Linear sweep for the smallest ε that flips the label while respecting
    the SNR floor.  Returns the first successful attack, or the last tried
    one if none succeeded."""
    last = None
    eps = step
    while eps <= max_eps:
        res = fgsm_attack(model, wav, target_label=target_label, epsilon=eps)
        last = res
        if res.flipped and res.snr_db >= snr_floor_db:
            return res
        eps += step
    return last
