"""Latency-oriented SISO estimator used by the distilled student trainer."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from estimation.channel_contract import (
    COMPLEX_COMPONENTS,
    NORMALIZED_FEATURE_SPEC,
    NUM_PILOTS,
    NUM_SYMBOLS,
    PILOT_SYMBOL_INDICES,
    RESIDUAL_DILATIONS,
    FeatureSpec,
    feature_spec_for_contract,
)
from estimation.channel_model import FeaturePreprocessor


COMPACT_MODEL_VARIANT = "compact_siso_v1"
SUPPORTED_NORMALIZATIONS = ("batch", "channel", "group", "none")
SUPPORTED_ACTIVATIONS = ("relu", "hardswish", "silu")


class ChannelNorm2d(nn.Module):
    """Normalize only the channel axis independently at every spatial point."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, inputs: Tensor) -> Tensor:
        mean = inputs.mean(dim=1, keepdim=True)
        variance = inputs.var(dim=1, keepdim=True, unbiased=False)
        normalized = (inputs - mean) * torch.rsqrt(variance + self.eps)
        return (
            normalized * self.weight[None, :, None, None]
            + self.bias[None, :, None, None]
        )


def _activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=False)
    if name == "hardswish":
        return nn.Hardswish(inplace=False)
    if name == "silu":
        return nn.SiLU(inplace=False)
    raise ValueError(f"Unsupported activation: {name!r}.")


def _normalization(name: str, channels: int) -> nn.Module:
    if name == "batch":
        return nn.BatchNorm2d(channels)
    if name == "channel":
        return ChannelNorm2d(channels)
    if name == "group":
        return nn.GroupNorm(1, channels)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported normalization: {name!r}.")


class CompactSeparableResidualBlock(nn.Module):
    """Depthwise/pointwise residual block with selectable cheap operators."""

    def __init__(
        self,
        channels: int,
        dilation: int,
        normalization: str,
        activation: str,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            3,
            padding=(dilation, 1),
            dilation=(dilation, 1),
            groups=channels,
            bias=normalization != "batch",
        )
        self.norm = _normalization(normalization, channels)
        self.activation1 = _activation(activation)
        self.expand = nn.Conv2d(channels, channels * 2, 1)
        self.activation2 = _activation(activation)
        self.project = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.activation1(self.norm(self.depthwise(inputs)))
        hidden = self.project(self.activation2(self.expand(hidden)))
        return inputs + hidden

    def fuse_batch_norm_for_inference(self) -> None:
        """Fold eval-mode BatchNorm parameters into the depthwise convolution."""

        if isinstance(self.norm, nn.BatchNorm2d):
            self.depthwise = fuse_conv_bn_eval(self.depthwise, self.norm)
            self.norm = nn.Identity()


class CompactSISOChannelEstimator(nn.Module):
    """Small SISO estimator with one shared FiLM projection for all blocks.

    The physical interpolation baseline, preprocessing contract, separable
    residual stages and folded two-pilot head match the original estimator's
    high-level structure. The student reduces width/depth and replaces four
    small FiLM GEMMs with one projection whose output is sliced per block.
    """

    def __init__(
        self,
        channels: int = 16,
        blocks: int = 3,
        input_contract: str = NORMALIZED_FEATURE_SPEC.contract,
        use_film: bool = True,
        normalization: str = "batch",
        activation: str = "relu",
        *,
        feature_spec: FeatureSpec | None = None,
    ) -> None:
        super().__init__()
        if channels < 1 or blocks < 1:
            raise ValueError("channels and blocks must be positive.")
        if normalization not in SUPPORTED_NORMALIZATIONS:
            raise ValueError(f"Unsupported normalization: {normalization!r}.")
        if activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {activation!r}.")

        self.channels = channels
        self.num_blocks = blocks
        self.normalization = normalization
        self.activation = activation
        self.feature_spec = feature_spec or feature_spec_for_contract(input_contract)
        if self.feature_spec.contract != input_contract:
            raise ValueError(
                "input_contract and feature_spec.contract must describe the same schema."
            )
        self.input_contract = self.feature_spec.contract
        self.use_film = use_film
        self.preprocessor = FeaturePreprocessor(self.feature_spec)
        self._context_indices = self.feature_spec.context_indices

        first_pilot, last_pilot = PILOT_SYMBOL_INDICES
        pilot_span = last_pilot - first_pilot
        alpha = (
            (torch.arange(NUM_SYMBOLS).float() - first_pilot) / pilot_span
        ).clamp(0, 1)
        self.register_buffer("alpha", alpha.view(1, 1, 1, -1))

        input_features = len(self.feature_spec.features)
        self.stem = nn.Conv2d(input_features, channels, 1)
        self.blocks = nn.ModuleList(
            CompactSeparableResidualBlock(
                channels,
                RESIDUAL_DILATIONS[index % len(RESIDUAL_DILATIONS)],
                normalization,
                activation,
            )
            for index in range(blocks)
        )
        self.film_generator = (
            nn.Linear(len(self._context_indices), blocks * 2 * channels)
            if use_film
            else None
        )
        if self.film_generator is not None:
            nn.init.zeros_(self.film_generator.weight)
            nn.init.zeros_(self.film_generator.bias)

        self.head = nn.Conv2d(2 * channels, COMPLEX_COMPONENTS * NUM_SYMBOLS, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _validate_inputs(self, inputs: Tensor) -> None:
        expected_features = len(self.feature_spec.features)
        if (
            inputs.ndim != 4
            or inputs.shape[1] != expected_features
            or inputs.shape[2] < 1
            or inputs.shape[3] != NUM_PILOTS
        ):
            raise ValueError(
                f"Expected input shape [B,{expected_features},M_sc,{NUM_PILOTS}], "
                "with M_sc > 0."
            )

    def baseline(self, inputs: Tensor) -> Tensor:
        """Return clamped linear interpolation of the two LS pilots."""

        real_index = self.feature_spec.index("h_ls_real")
        imag_index = self.feature_spec.index("h_ls_imag")
        pilots = inputs[:, (real_index, imag_index)]
        return pilots[..., :1] * (1 - self.alpha) + pilots[..., 1:] * self.alpha

    def forward(self, inputs: Tensor) -> Tensor:
        self._validate_inputs(inputs)
        features, output_scale = self.preprocessor(inputs)
        hidden = self.stem(features)
        context = features[:, self._context_indices].mean(dim=(2, 3))

        film_values: Tensor | None = None
        if self.film_generator is not None:
            film_values = self.film_generator(context).reshape(
                -1, self.num_blocks, 2, self.channels
            )
        for index, block in enumerate(self.blocks):
            hidden = block(hidden)
            if film_values is not None:
                gamma = film_values[:, index, 0, :, None, None]
                beta = film_values[:, index, 1, :, None, None]
                hidden = hidden * (1 + gamma) + beta

        folded = torch.cat((hidden[..., :1], hidden[..., 1:]), dim=1)
        head_output = self.head(folded)
        correction = head_output.squeeze(-1).reshape(
            -1, COMPLEX_COMPONENTS, NUM_SYMBOLS, inputs.shape[2]
        )
        correction = correction.transpose(2, 3).float()
        return self.baseline(inputs) + correction * output_scale

    def fused_for_inference(self) -> CompactSISOChannelEstimator:
        """Return an eval-mode copy with every BatchNorm folded into a conv."""

        if self.training:
            raise RuntimeError("Call eval() before fusing BatchNorm for inference.")
        fused = deepcopy(self)
        for block in fused.blocks:
            block.fuse_batch_norm_for_inference()
        return fused

