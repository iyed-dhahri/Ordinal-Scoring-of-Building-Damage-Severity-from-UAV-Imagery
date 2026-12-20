"""
models/net.py
=============
One backbone, two heads.

    encoder-decoder (segmentation_models_pytorch)
        -> refine (3x3 conv + BN + ReLU)
            -> semantic head  : NUM_CLASSES logits
            -> ordinal head   : K-1 CORN threshold logits     [head='ordinal']

head='flat' is the ABLATION: the ordinal head is removed and severity is read
back from the semantic argmax, i.e. plain multi-class segmentation. Everything
else stays identical, so the two differ only in the ordinal formulation.

Backbones: pspnet | deeplabv3plus | segformer | unet | attunet
"""
from __future__ import annotations
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODERS = {"pspnet": "resnet101", "deeplabv3plus": "resnet101",
            "segformer": "mit_b2", "unet": "resnet34", "attunet": "resnet34"}


def _backbone(arch, encoder, pretrained):
    import segmentation_models_pytorch as smp
    w = "imagenet" if pretrained else None
    if arch == "pspnet":
        net = smp.PSPNet(encoder, encoder_weights=w, classes=1)
    elif arch == "deeplabv3plus":
        net = smp.DeepLabV3Plus(encoder, encoder_weights=w, classes=1)
    elif arch == "segformer":
        net = smp.Segformer(encoder, encoder_weights=w, classes=1)
    elif arch == "unet":
        net = smp.Unet(encoder, encoder_weights=w, classes=1)
    elif arch == "attunet":
        net = smp.Unet(encoder, encoder_weights=w, classes=1,
                       decoder_attention_type="scse")
    else:
        raise ValueError(f"unknown arch {arch}")
    net.segmentation_head = nn.Identity()          # we use decoder features
    return net


def _decode(net, x):
    """encoder -> decoder. smp < 0.5 decoders take forward(*features), smp >= 0.5
    take forward(features); decided from the signature, NOT by catching TypeError
    (that would also swallow a genuine TypeError raised inside the decoder)."""
    f = net.encoder(x)
    params = inspect.signature(net.decoder.forward).parameters.values()
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return net.decoder(*f)
    return net.decoder(f)


def _feature_width(net, size=256):
    """Channel count of the decoder features, probed with a dummy forward
    (256 px: deep enough for every encoder's output stride of 32)."""
    was_training = net.training
    net.eval()
    with torch.no_grad():
        d = _decode(net, torch.zeros(1, 3, size, size))
    net.train(was_training)
    return d.shape[1]


class TriageNet(nn.Module):
    """
    sem='joint6' : semantic head over 6 classes (bg, 4 damage levels, road)
    sem='fact3'  : factorised -- semantic head over bg / building / road only;
                   severity comes exclusively from the severity head
    sev='ordinal': K-1 CORN logits      sev='nominal': K softmax logits
    sev='none'   : no severity head (joint6 only; severity from building logits)
    Legacy: head='ordinal' == (joint6, ordinal), head='flat' == (joint6, none).
    """

    def __init__(self, arch="segformer", num_classes=6, num_levels=4,
                 encoder=None, pretrained=True, head=None, sem=None, sev=None):
        super().__init__()
        if head is not None:                              # legacy spelling
            assert head in ("ordinal", "flat") and sem is None and sev is None
            sem, sev = "joint6", ("ordinal" if head == "ordinal" else "none")
        sem, sev = sem or "joint6", sev or "ordinal"
        assert sem in ("joint6", "fact3") and sev in ("ordinal", "nominal", "none")
        if sem == "fact3" and sev == "none":
            raise ValueError("a factorised model needs a severity head")
        self.sem_type, self.sev_type = sem, sev
        self.head_type = {"ordinal": "ordinal", "none": "flat"}.get(sev, sev)
        self.net = _backbone(arch, encoder or ENCODERS[arch], pretrained)
        c = _feature_width(self.net)
        self.refine = nn.Sequential(
            nn.Conv2d(c, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.semantic_head = nn.Conv2d(256, 6 if sem == "joint6" else 3, 1)
        self.ordinal_head = nn.Conv2d(256, num_levels - 1, 1) if sev == "ordinal" else None
        self.nominal_head = nn.Conv2d(256, num_levels, 1) if sev == "nominal" else None

    def forward(self, x):
        f = self.refine(_decode(self.net, x))
        out = {"semantic": self.semantic_head(f),
               "ordinal": self.ordinal_head(f) if self.ordinal_head is not None else None,
               "nominal": self.nominal_head(f) if self.nominal_head is not None else None}
        for k, v in out.items():
            if v is not None and v.shape[-2:] != x.shape[-2:]:
                out[k] = F.interpolate(v, x.shape[-2:], mode="bilinear", align_corners=False)
        return out


def build_from_ckpt(ck, pretrained=False):
    """Model for a checkpoint written by any version of train.py."""
    if "sem" in ck:
        return TriageNet(ck["arch"], pretrained=pretrained, sem=ck["sem"], sev=ck["sev"])
    return TriageNet(ck["arch"], pretrained=pretrained, head=ck["head"])


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6
