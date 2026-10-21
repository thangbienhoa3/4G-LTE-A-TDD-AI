"""Small students for the trained optional-SRS teacher, with its unchanged I/O."""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

from estimation.channel_contract import NUM_SYMBOLS, RESIDUAL_DILATIONS
from estimation.channel_model import SeparableResidualBlock
from estimation.history_channel_model import HistoryChannelEstimator
from estimation.srs_history import CONTRACT_FINGERPRINT, validate_inputs


class FlatResidualBlock(nn.Module):
    """Frequency-only separable block after the two pilots become feature planes."""

    def __init__(self, channels, dilation, normalization="batch"):
        super().__init__()
        self.pre_norm = normalization == "group"
        self.depthwise = nn.Conv1d(channels, channels, 3, padding=dilation,
                                   dilation=dilation, groups=channels, bias=self.pre_norm)
        self.norm = nn.GroupNorm(1, channels) if self.pre_norm else nn.BatchNorm1d(channels)
        self.expand = nn.Conv1d(channels, 2 * channels, 1)
        self.project = nn.Conv1d(2 * channels, channels, 1)

    def forward(self, inputs):
        activation = torch.nn.functional.silu if self.pre_norm else torch.relu
        hidden = self.depthwise(activation(self.norm(inputs))) if self.pre_norm else activation(self.norm(self.depthwise(inputs)))
        return inputs + self.project(activation(self.expand(hidden)))

    def fuse_batch_norm_for_inference(self):
        """Fold fixed eval BN statistics without changing the training checkpoint."""
        if isinstance(self.norm, nn.BatchNorm1d):
            self.depthwise = torch.nn.utils.fusion.fuse_conv_bn_eval(self.depthwise, self.norm)
            self.norm = nn.Identity()


class OptionalSRSStudent(HistoryChannelEstimator):
    """Keep V3 units/shapes/masking; reduce width/depth independently of teacher.

    ``batch`` uses the existing BN/ReLU compact blocks. ``group`` preserves
    the teacher's pre-normalization/SiLU block order at a smaller width.
    ``flat`` uses BN/ReLU Conv1d after folding pilot columns into features;
    it retains the frequency grid and the per-Rx interpolation baseline.
    """

    def __init__(self, channels=16, blocks=4, normalization="group", context_hidden=0):
        if normalization not in ("group", "batch", "flat", "flat_group"):
            raise ValueError("Expected group, batch, flat or flat_group architecture.")
        super().__init__(channels, blocks)
        self.normalization = normalization
        self.context_hidden = 0
        if normalization == "group":
            self.blocks = nn.ModuleList(SeparableResidualBlock(
                channels, RESIDUAL_DILATIONS[i % len(RESIDUAL_DILATIONS)]) for i in range(blocks))
        elif normalization.startswith("flat"):
            # Fold DMRS pilot columns into eight feature planes, then append
            # five gated SRS planes and one Doppler plane. K/units stay intact.
            self.stem = nn.Conv1d(14, channels, 1)
            self.blocks = nn.ModuleList(FlatResidualBlock(channels,
                RESIDUAL_DILATIONS[i % len(RESIDUAL_DILATIONS)],
                "group" if normalization == "flat_group" else "batch") for i in range(blocks))
            self.head = nn.Conv1d(channels, 2 * NUM_SYMBOLS, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        if context_hidden:
            self.add_nonlinear_context(context_hidden)

    @torch.no_grad()
    def add_nonlinear_context(self, hidden=8):
        """Upgrade linear FiLM conditioning while preserving its initial mapping.

        The four context features are nonnegative under V3: log noise, log
        power, normalized Doppler, and coverage. Four identity ReLU units
        therefore reproduce the existing linear map; extra units start with
        zero output weights and can learn nonlinear context corrections.
        """
        if not isinstance(hidden, int) or hidden < 4:
            raise ValueError("Nonlinear context needs at least four hidden units.")
        if self.context_hidden:
            if self.context_hidden != hidden:
                raise ValueError("Cannot silently change an existing context architecture.")
            return
        original = self.film_generator
        first = nn.Linear(4, hidden).to(device=original.weight.device, dtype=original.weight.dtype)
        last = nn.Linear(hidden, original.out_features).to(device=original.weight.device, dtype=original.weight.dtype)
        first.weight[:4].copy_(torch.eye(4, device=original.weight.device, dtype=original.weight.dtype))
        first.bias.zero_()
        last.weight.zero_()
        last.weight[:, :4].copy_(original.weight)
        last.bias.copy_(original.bias)
        self.film_generator = nn.Sequential(first, nn.ReLU(), last)
        self.film_generator.train(original.training)
        self.context_hidden = hidden

    def forward(self, dmrs, srs, doppler):
        """Use the original V3 contract for every architecture, including flat 1D."""
        if not self.normalization.startswith("flat"):
            return super().forward(dmrs, srs, doppler)
        if not torch.onnx.is_in_onnx_export():
            validate_inputs(dmrs, srs, doppler)
        batch, rx, _, _, k = dmrs.shape
        pilots = dmrs.reshape(-1, 4, 2, k)
        associated = self.srs_features(srs.reshape(-1, 5, k))
        fd = (doppler / 300.)[:, None].expand(batch, rx, 1).reshape(-1, 1)
        features = torch.cat((pilots[:, :2], torch.log1p(pilots[:, 2:])), dim=1)
        hidden = self.stem(torch.cat((features.reshape(-1, 8, k), associated,
                                      fd[:, :, None].expand(-1, -1, k)), dim=1))
        context = torch.cat((features[:, 2:].mean((2, 3)), fd,
                             associated[:, 2].mean(1, keepdim=True)), dim=1)
        film = self.film_generator(context).reshape(-1, self.num_blocks, 2, self.channels)
        for index, block in enumerate(self.blocks):
            hidden = block(hidden)
            hidden = hidden * (1 + film[:, index, 0, :, None]) + film[:, index, 1, :, None]
        correction = self.head(hidden).reshape(-1, 2, NUM_SYMBOLS, k).transpose(2, 3)
        baseline = pilots[:, :2, 0, :, None] * (1 - self.alpha) + pilots[:, :2, 1, :, None] * self.alpha
        return (baseline + correction).reshape(batch, rx, 2, k, NUM_SYMBOLS)

    def fused_for_inference(self):
        """Return an independent eval copy; fold only BatchNorm with fixed stats."""
        result = copy.deepcopy(self).cpu().eval()
        if self.normalization in ("batch", "flat"):
            for block in result.blocks:
                block.fuse_batch_norm_for_inference()
        return result

    @torch.no_grad()
    def initialize_from_teacher(self, teacher):
        """Prune consistent hidden/expanded channels; never alter teacher tensors.

        Ranking uses weights only, never validation/test targets. GroupNorm
        changes its reduction domain after pruning, so output equality is
        neither assumed nor claimed. BN students use their native initialization.
        """
        if self.normalization != "group":
            return {"kind": "native student initialization; no compatible teacher weight mapping"}
        if self.context_hidden:
            raise ValueError("Initialize teacher weights before upgrading context.")
        if self.channels > teacher.channels or self.num_blocks > teacher.num_blocks:
            raise ValueError("Student exceeds teacher width/depth.")
        width = teacher.channels
        rank = teacher.head.weight.abs().sum((0, 2, 3)).reshape(2, width).sum(0)
        ids = rank.topk(self.channels).indices.sort().values
        self.stem.weight.copy_(teacher.stem.weight[ids])
        self.stem.bias.copy_(teacher.stem.bias[ids])
        self.head.weight.copy_(teacher.head.weight[:, torch.cat((ids, ids + width))])
        self.head.bias.copy_(teacher.head.bias)
        for index, block in enumerate(self.blocks):
            source, dest = teacher.blocks[index].layers, block.layers
            for attr in ("weight", "bias"):
                getattr(dest[0], attr).copy_(getattr(source[0], attr)[ids])
                getattr(dest[2], attr).copy_(getattr(source[2], attr)[ids])
            expansion = source[5].weight[ids].abs().sum((0, 2, 3))
            expanded = expansion.topk(2 * self.channels).indices.sort().values
            dest[3].weight.copy_(source[3].weight[expanded][:, ids])
            dest[3].bias.copy_(source[3].bias[expanded])
            dest[5].weight.copy_(source[5].weight[ids][:, expanded])
            dest[5].bias.copy_(source[5].bias[ids])
            for plane in range(2):
                old = index * 2 * width + plane * width + ids
                new = slice(index * 2 * self.channels + plane * self.channels,
                            index * 2 * self.channels + (plane + 1) * self.channels)
                self.film_generator.weight[new].copy_(teacher.film_generator.weight[old])
                self.film_generator.bias[new].copy_(teacher.film_generator.bias[old])
        return {"kind": "weight-ranked structured warm start", "hidden_indices": ids.tolist()}

    @torch.no_grad()
    def initialize_from_flat_student(self, donor):
        """Shrink a trained 1D student consistently before a new KD refinement.

        Keep the same block dilations and normalization family. Ranking only
        uses weights; the donor and its BN buffers remain unchanged. Smaller
        widths require retraining and independent validation, including for BN.
        """
        if (self.context_hidden or donor.context_hidden
                or not self.normalization.startswith("flat") or self.normalization != donor.normalization
                or self.channels > donor.channels or self.num_blocks != donor.num_blocks):
            raise ValueError("Flat pruning requires matching block count and normalization, and no width increase.")
        ids = donor.head.weight.abs().sum((0, 2)).topk(self.channels).indices.sort().values
        self.stem.weight.copy_(donor.stem.weight[ids])
        self.stem.bias.copy_(donor.stem.bias[ids])
        self.head.weight.copy_(donor.head.weight[:, ids])
        self.head.bias.copy_(donor.head.bias)
        for index, (block, source) in enumerate(zip(self.blocks, donor.blocks)):
            block.depthwise.weight.copy_(source.depthwise.weight[ids])
            if block.depthwise.bias is not None:
                block.depthwise.bias.copy_(source.depthwise.bias[ids])
            for name in ("weight", "bias", "running_mean", "running_var"):
                if hasattr(source.norm, name):
                    getattr(block.norm, name).copy_(getattr(source.norm, name)[ids])
            if hasattr(source.norm, "num_batches_tracked"):
                block.norm.num_batches_tracked.copy_(source.norm.num_batches_tracked)
            expanded = source.project.weight[ids].abs().sum((0, 2)).topk(2 * self.channels).indices.sort().values
            block.expand.weight.copy_(source.expand.weight[expanded][:, ids])
            block.expand.bias.copy_(source.expand.bias[expanded])
            block.project.weight.copy_(source.project.weight[ids][:, expanded])
            block.project.bias.copy_(source.project.bias[ids])
            for plane in range(2):
                old = index * 2 * donor.channels + plane * donor.channels + ids
                new = slice(index * 2 * self.channels + plane * self.channels,
                            index * 2 * self.channels + (plane + 1) * self.channels)
                self.film_generator.weight[new].copy_(donor.film_generator.weight[old])
                self.film_generator.bias[new].copy_(donor.film_generator.bias[old])
        return {"kind": "structured pruning of trained flat student", "hidden_indices": ids.tolist()}


def load_optional_student(path: Path):
    """Strictly restore an unfused training checkpoint under the current contract."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("model_variant") != "optional_srs_student"
            or checkpoint.get("contract_fingerprint") != CONTRACT_FINGERPRINT):
        raise ValueError("Expected optional_srs_student with current contract.")
    model = OptionalSRSStudent(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()
