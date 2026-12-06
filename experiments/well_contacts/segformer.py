"""SegFormer-B2 with a one-channel contact head and native RGB tiles."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def _contiguous_mps_batch_norm_input(_module, inputs):
    # Metal's BatchNorm backward needs a contiguous input after feature fusion.
    if inputs[0].device.type == "mps":
        return (inputs[0].contiguous(),)


class SegFormerB2(nn.Module):
    def __init__(self, network, *, freeze_encoder=False):
        super().__init__()
        self.network = network
        self.network.decode_head.batch_norm.register_forward_pre_hook(_contiguous_mps_batch_norm_input)
        self.freeze_encoder = freeze_encoder
        self.native_detail = None
        if freeze_encoder:
            self.network.segformer.requires_grad_(False).eval()
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.network.segformer.eval()
        return self

    def enable_native_head(self):
        classifier = self.network.decode_head.classifier
        # Retain the coarse contact logit and learn a separate residual for
        # each pixel in its 4×4 footprint on the original input grid.
        projection = nn.Conv2d(classifier.in_channels, 17, kernel_size=1)
        with torch.no_grad():
            projection.weight.zero_()
            projection.bias.zero_()
            projection.weight[0].copy_(classifier.weight[0])
            projection.bias[0].copy_(classifier.bias[0])
        self.network.decode_head.classifier = projection
        # A shallow native RGB skip keeps the evidence between coarse samples.
        self.native_detail = nn.Sequential(nn.Conv2d(4, 12, 3, padding=1), nn.GELU(),
                                           nn.Conv2d(12, 1, 3, padding=1))
        nn.init.zeros_(self.native_detail[-1].weight)
        nn.init.zeros_(self.native_detail[-1].bias)

    def forward(self, rgb):
        normalized = (rgb - self.mean) / self.std
        logits = self.network(pixel_values=normalized).logits
        if self.native_detail is None:
            return logits
        height, width = rgb.shape[-2:]
        coarse = F.interpolate(logits[:, :1], (height, width), mode="bilinear", align_corners=False)
        detail = F.pixel_shuffle(logits[:, 1:], 4)[:, :, :height, :width]
        contacts = coarse + detail
        return contacts + self.native_detail(torch.cat((normalized, contacts), dim=1))


def _check_b2(config):
    if list(config.depths) != [3, 4, 6, 3] or list(config.hidden_sizes) != [64, 128, 320, 512]:
        raise ValueError("Expected the MiT-B2 encoder architecture")


def from_pretrained(directory: Path, *, freeze_encoder=False):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    config = SegformerConfig.from_json_file(str(directory / "config.json"))
    _check_b2(config)
    network = SegformerForSemanticSegmentation(config)
    weights = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    network.load_state_dict(weights, strict=True)
    network.decode_head.classifier = nn.Conv2d(config.decoder_hidden_size, 1, kernel_size=1)
    config.id2label = {0: "contact"}
    config.label2id = {"contact": 0}
    return SegFormerB2(network, freeze_encoder=freeze_encoder), {"segformer": config.to_dict()}


def from_config(config, *, freeze_encoder=False):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    model_config = SegformerConfig.from_dict(config["segformer"])
    _check_b2(model_config)
    if model_config.num_labels != 1:
        raise ValueError("Expected a one-channel SegFormer contact checkpoint")
    model = SegFormerB2(SegformerForSemanticSegmentation(model_config), freeze_encoder=freeze_encoder)
    if config.get("native_head"):
        model.enable_native_head()
    return model
