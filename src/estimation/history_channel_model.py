"""Compact two-branch estimator with explicit SRS coverage and measurement age."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from estimation.channel_contract import NUM_SYMBOLS, PILOT_SYMBOL_INDICES, RESIDUAL_DILATIONS
from estimation.compact_channel_model import CompactSeparableResidualBlock, CompactSISOChannelEstimator
from estimation.srs_history import CONTRACT_FINGERPRINT, HISTORY_LENGTH, validate_inputs


def load_history_checkpoint(path: str) -> HistoryChannelEstimator:
    """Restore v3 weights strictly; refuse a legacy or mismatched semantic contract."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("contract_fingerprint") != CONTRACT_FINGERPRINT:
        raise ValueError("History checkpoint contract fingerprint mismatch.")
    config = checkpoint["config"]
    if config.get("model_variant") != "srs_history_v3":
        raise ValueError("Expected srs_history_v3 model variant.")
    model = HistoryChannelEstimator(int(config["channels"]), int(config["blocks"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()


class HistoryChannelEstimator(nn.Module):
    """Fuse DMRS [B,R,4,2,K], SRS [B,R,J,6,K] and Doppler [B,1].

    Output is normalized Re/Im channel [B,R,2,K,14]. Rx branches share weights
    but are processed independently. The receiver must validate the contract
    before ONNX execution; Python validation is skipped only while exporting.
    """

    def __init__(self, channels: int = 16, blocks: int = 3) -> None:
        super().__init__()
        if channels < 1 or blocks < 1:
            raise ValueError("channels and blocks must be positive.")
        self.channels, self.num_blocks = channels, blocks
        self.stem = nn.Conv2d(11, channels, 1)
        self.blocks = nn.ModuleList(
            CompactSeparableResidualBlock(channels, RESIDUAL_DILATIONS[i % len(RESIDUAL_DILATIONS)], "batch", "relu")
            for i in range(blocks)
        )
        self.film_generator = nn.Linear(4, blocks * 2 * channels)
        self.head = nn.Conv2d(2 * channels, 2 * NUM_SYMBOLS, 1)
        first, last = PILOT_SYMBOL_INDICES
        self.register_buffer("alpha", ((torch.arange(NUM_SYMBOLS).float() - first) / (last - first)).clamp(0, 1).view(1, 1, 1, -1))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.film_generator.weight)
        nn.init.zeros_(self.film_generator.bias)

    @staticmethod
    def pool_history(srs: Tensor) -> Tensor:
        """Pool each frequency using only measured REs, with age/noise weights.

        No interpolation is performed before pooling. Missing entries have no
        influence, and permuting history events leaves the result unchanged.
        The 10 ms decay is an experimental prior, not a channel coherence claim.
        """
        mask = srs[:, :, 2]
        age = srs[:, :, 3] * mask
        noise = srs[:, :, 4] * mask
        weight = mask * torch.exp(-age / 10.0) / (noise + 0.1)
        denominator = weight.sum(1).clamp_min(1e-8)
        def average(index: int) -> Tensor:
            return (srs[:, :, index] * mask * weight).sum(1) / denominator
        # Padding length must not change evidence from the same measurements.
        coverage = (mask.sum(1) / HISTORY_LENGTH).clamp(max=1)
        return torch.stack((average(0), average(1), coverage, average(3) / 10.0,
                            torch.log1p(average(4)), torch.log1p(average(5))), dim=1)

    def initialize_from_student(self, student: CompactSISOChannelEstimator) -> dict[str, str]:
        """Transfer compatible weights explicitly; never reinterpret old SNR weights."""
        if (student.channels != self.channels or student.num_blocks != self.num_blocks
                or student.normalization != "batch" or student.activation != "relu"
                or student.feature_spec.contract != "lte_h5_v2" or student.film_generator is None):
            raise ValueError("Warm start requires a matching batch/relu lte_h5_v2 compact student.")
        self.blocks.load_state_dict(student.blocks.state_dict(), strict=True)
        self.head.load_state_dict(student.head.state_dict(), strict=True)
        with torch.no_grad():
            self.stem.weight.zero_()
            self.stem.bias.copy_(student.stem.bias)
            for new, old in ((0, 0), (1, 1), (4, 2), (5, 3), (10, 5)):
                self.stem.weight[:, new].copy_(student.stem.weight[:, old])
            self.film_generator.weight.zero_()
            self.film_generator.bias.copy_(student.film_generator.bias)
            self.film_generator.weight[:, 2].copy_(student.film_generator.weight[:, 1])
            self.film_generator.weight[:, 3].copy_(student.film_generator.weight[:, 2])
        return {"copied": "blocks, head, LS/SRS/Doppler stem, Doppler/age FiLM",
                "reset": "SNR weights discarded; new noise/power/mask/age stem weights zero",
                "warning": "new SRS pooling and age semantics differ; no output equivalence promised"}

    def forward(self, dmrs: Tensor, srs: Tensor, doppler: Tensor) -> Tensor:
        """Return a channel estimate from finite, normalized observations."""
        if not torch.onnx.is_in_onnx_export():
            validate_inputs(dmrs, srs, doppler)
        b, r, _, _, k = dmrs.shape
        pilots = dmrs.reshape(-1, 4, 2, k).transpose(2, 3)
        history = self.pool_history(srs.reshape(-1, srs.shape[2], 6, k))
        fd = (doppler / 300.0)[:, None].expand(b, r, 1).reshape(-1, 1)
        dmrs_features = torch.cat((pilots[:, :2], torch.log1p(pilots[:, 2:])), dim=1)
        history_features = history.unsqueeze(-1).expand(-1, -1, -1, 2)
        fd_features = fd[:, :, None, None].expand(-1, -1, k, 2)
        hidden = self.stem(torch.cat((dmrs_features, history_features, fd_features), dim=1))
        context = torch.cat((dmrs_features[:, 2:].mean((2, 3)), fd,
                             history[:, 3].mean(1, keepdim=True)), dim=1)
        film = self.film_generator(context).reshape(-1, self.num_blocks, 2, self.channels)
        for index, block in enumerate(self.blocks):
            hidden = block(hidden)
            hidden = hidden * (1 + film[:, index, 0, :, None, None]) + film[:, index, 1, :, None, None]
        folded = torch.cat((hidden[..., :1], hidden[..., 1:]), dim=1)
        correction = self.head(folded).squeeze(-1).reshape(-1, 2, NUM_SYMBOLS, k).transpose(2, 3)
        baseline = pilots[:, :2, :, :1] * (1 - self.alpha) + pilots[:, :2, :, 1:] * self.alpha
        return (baseline + correction).reshape(b, r, 2, k, NUM_SYMBOLS)
