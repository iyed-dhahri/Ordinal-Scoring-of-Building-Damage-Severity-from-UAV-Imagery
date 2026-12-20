"""
losses/corn.py
==============
Dense (per-pixel) CORN ordinal loss + the composite training objective.

CORN (Shi, Cao & Raschka, 2021) turns a K-level ordinal target into K-1
cumulative binary tasks "is level > k?", modelled as CONDITIONAL probabilities
P(y>k | y>k-1). The unconditional probabilities follow by the chain rule:

    P(y>k) = prod_{j<=k} sigmoid(logit_j)

Each factor is <= 1, so the sequence is monotonically non-increasing: rank
consistency is guaranteed by construction, with no weight-sharing constraint
(CORAL's limitation).

Our adaptation: apply this DENSELY (one set of K-1 logits per pixel) and
supervise only where a validity mask says the pixel is a building. That masked,
dense formulation is the part that is specific to segmentation.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def corn_loss(logits, target, valid, num_levels):
    """
    logits : (B, K-1, H, W) threshold logits
    target : (B, H, W)      level 0..K-1
    valid  : (B, H, W)      1 where the ordinal label applies (building pixels)
    Mean binary cross-entropy over the conditional subsets, valid pixels only.
    """
    B, Km1, H, W = logits.shape
    flat = logits.permute(0, 2, 3, 1).reshape(-1, Km1)
    tgt = target.reshape(-1)
    m = valid.reshape(-1).bool()
    flat, tgt = flat[m], tgt[m]
    if tgt.numel() == 0:                       # tile with no buildings
        return logits.sum() * 0.0
    flat = flat.float()                        # BCE in fp32 under autocast

    total, count = logits.new_zeros(()), 0
    for k in range(num_levels - 1):
        sub = tgt > (k - 1)                    # conditional subset: reached rung k
        n = int(sub.sum())
        if n == 0:
            continue
        total = total + F.binary_cross_entropy_with_logits(
            flat[sub, k], (tgt[sub] > k).float(), reduction="sum")
        count += n
    return total / max(count, 1)


@torch.no_grad()
def corn_probs(logits):
    """(B,K-1,H,W) conditional logits -> unconditional P(y>k), monotonic."""
    return torch.cumprod(torch.sigmoid(logits), dim=1)


@torch.no_grad()
def corn_level(logits):
    """-> (B,H,W) predicted level = number of thresholds passed."""
    return (corn_probs(logits) > 0.5).sum(1).long()


@torch.no_grad()
def corn_severity(logits):
    """-> (B,H,W) continuous severity in [0,K-1] via E[Y] = sum_k P(Y>k)."""
    return corn_probs(logits).sum(1)


@torch.no_grad()
def level_from_output(out, semantic_to_level, num_levels):
    """
    Head-agnostic decode so all variants are scored identically: every model
    gives a severity for EVERY pixel, and the metrics read it on ground-truth
    building pixels, i.e. they measure severity GIVEN that the pixel is a building.
      ordinal head -> CORN threshold decode
      nominal head -> argmax of the severity softmax
      no head      -> argmax over the four building-class logits of the joint
                      semantic head (a full 6-way argmax would score a building
                      pixel predicted as background/road as 'intact', penalising
                      the flat head for segmentation misses)
    """
    if out.get("ordinal") is not None:
        return corn_level(out["ordinal"].float())
    if out.get("nominal") is not None:
        return out["nominal"].argmax(1).long()
    classes = sorted(semantic_to_level)
    levels = torch.tensor([semantic_to_level[c] for c in classes],
                          device=out["semantic"].device)
    return levels[out["semantic"][:, classes].argmax(1)].long()


@torch.no_grad()
def level_probs(out, semantic_to_level, num_levels, T=1.0):
    """(B,K,H,W) per-pixel distribution over damage levels, for every head type.
    T: temperature applied to the severity logits (post-hoc calibration; it does
    not change the decoded level of any head)."""
    if out.get("ordinal") is not None:
        pi = corn_probs(out["ordinal"].float() / T)              # P(y>k), k<K-1
        one = torch.ones_like(pi[:, :1]); zero = torch.zeros_like(pi[:, :1])
        upper = torch.cat([one, pi], 1); lower = torch.cat([pi, zero], 1)
        return (upper - lower).clamp_min(0)                      # P(y=k)
    if out.get("nominal") is not None:
        return torch.softmax(out["nominal"].float() / T, 1)
    classes = sorted(semantic_to_level)
    return torch.softmax(out["semantic"][:, classes].float() / T, 1)


@torch.no_grad()
def building_from_output(out):
    """(B,H,W) bool: predicted building pixels (joint 6-class or factorised 3-class)."""
    sem = out["semantic"].argmax(1)
    if out["semantic"].shape[1] == 3:
        return sem == 1
    return (sem >= 1) & (sem <= 4)


@torch.no_grad()
def composed_semantic(out, semantic_to_level, num_levels):
    """(B,H,W) six-class map as deployed: building pixels (from the semantic head)
    carry the decoded severity, i.e. class 1 + level; road = 5; else 0."""
    sem = out["semantic"].argmax(1)
    road = sem == (2 if out["semantic"].shape[1] == 3 else 5)
    lvl = level_from_output(out, semantic_to_level, num_levels)
    comp = torch.zeros_like(sem)
    b = building_from_output(out)
    comp[b] = 1 + lvl[b]
    comp[road] = 5
    return comp


class FocalCE(nn.Module):
    """Focal cross-entropy (gamma=0 reduces to weighted CE)."""

    def __init__(self, weight=None, gamma=2.0, ignore_index=255):
        super().__init__()
        self.register_buffer("w", weight)
        self.gamma, self.ignore = gamma, ignore_index

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w,
                             ignore_index=self.ignore, reduction="none")
        valid = target != self.ignore
        if self.gamma == 0:
            return ce[valid].mean() if valid.any() else ce.sum() * 0
        pt = torch.exp(-ce.clamp(max=30))
        loss = (1 - pt) ** self.gamma * ce
        return loss[valid].mean() if valid.any() else loss.sum() * 0


class Objective(nn.Module):
    """
    L = L_semantic + lambda * L_severity
      L_semantic on the 6-class (joint) or 3-class (factorised) target, all pixels
      L_severity: dense CORN (ordinal head) or masked CE (nominal head), building
                  pixels only; absent for the joint flat head.
    """

    def __init__(self, num_levels=4, lam=1.0, weight=None, focal=True, gamma=2.0):
        super().__init__()
        self.num_levels, self.lam = num_levels, lam
        self.sem = FocalCE(weight, gamma if focal else 0.0)
        self.register_buffer("to3", torch.tensor([0, 1, 1, 1, 1, 2]), persistent=False)

    def forward(self, out, batch):
        tgt = batch["semantic"]
        if out["semantic"].shape[1] == 3:              # factorised: bg/building/road
            tgt = self.to3[tgt]
        ls = self.sem(out["semantic"], tgt)
        if out.get("ordinal") is not None:
            lo = corn_loss(out["ordinal"], batch["ordinal"].clamp(0, self.num_levels - 1),
                           batch["building_mask"], self.num_levels)
        elif out.get("nominal") is not None:
            lo = F.cross_entropy(out["nominal"].float(), batch["ordinal"], ignore_index=255,
                                 reduction="sum") / batch["building_mask"].sum().clamp_min(1)
        else:                                          # joint flat head
            return {"total": ls, "sem": ls.detach(), "ord": ls.detach() * 0}
        return {"total": ls + self.lam * lo, "sem": ls.detach(), "ord": lo.detach()}
