"""Composable preprocessing and neural models for SISO channel estimation."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from estimation.channel_contract import (
    COMPLEX_COMPONENTS,
    DIVIDE_BY_LS_RMS,
    IDENTITY_TRANSFORM,
    LOG1P_NORMALIZE,
    MIN_MAX_NORMALIZE,
    NOISE_TO_LOG10,
    NORMALIZED_FEATURE_SPEC,
    NUM_PILOTS,
    NUM_SYMBOLS,
    PILOT_SYMBOL_INDICES,
    RESIDUAL_DILATIONS,
    FeatureSpec,
    feature_spec_for_contract,
)


class FeaturePreprocessor(nn.Module):
    """Apply the versioned, parameter-free transforms in a feature spec.

    Keeping this component inside the model guarantees that training and
    inference execute the same transformations. It has no state-dict entries,
    preserving compatibility with checkpoints created before the refactor.
    """

    def __init__(self, feature_spec: FeatureSpec) -> None:
        super().__init__()
        self.feature_spec = feature_spec
        self._ls_indices = (
            feature_spec.index("h_ls_real"),
            feature_spec.index("h_ls_imag"),
        )

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor | float]:
        """Return transformed features and the correction output scale."""

        inputs = inputs.float()
        ls = inputs[:, self._ls_indices]
        ls_power = ls.square().sum(1, keepdim=True).mean((2, 3), True)
        ls_rms = ls_power.clamp_min(1e-8).sqrt()

        transformed: list[Tensor] = []
        for index, definition in enumerate(self.feature_spec.features):
            value = inputs[:, index : index + 1]
            if definition.transform == IDENTITY_TRANSFORM:
                result = value
            elif definition.transform == DIVIDE_BY_LS_RMS:
                result = value / ls_rms
            elif definition.transform == NOISE_TO_LOG10:
                normalized_noise = value.clamp_min(0) / ls_rms.square()
                result = normalized_noise.clamp_min(1e-10).log10() / 10
            elif definition.transform == LOG1P_NORMALIZE:
                result = torch.log1p(value.clamp_min(0)) / float(
                    definition.transform_parameter
                )
            elif definition.transform == MIN_MAX_NORMALIZE:
                result = (value - float(definition.transform_offset)) / float(
                    definition.transform_scale
                )
            else:  # Guard against a spec deserialized without validation.
                raise ValueError(
                    f"Unsupported transform {definition.transform!r} for "
                    f"feature {definition.name!r}."
                )
            transformed.append(result)

        output_scale: Tensor | float = (
            ls_rms if self.feature_spec.output_scale == "ls_rms" else 1.0
        )
        return torch.cat(transformed, dim=1), output_scale


class SeparableResidualBlock(nn.Module):
    """Mix frequency neighbors and both pilot columns with a residual block."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.SiLU(),
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=(dilation, 1),
                dilation=(dilation, 1),
                groups=channels,
            ),
            nn.Conv2d(channels, channels * 2, 1),
            nn.SiLU(),
            nn.Conv2d(channels * 2, channels, 1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Return the residual block output."""

        return inputs + self.layers(inputs)


class SISOChannelEstimator(nn.Module):
    """Estimate a complete SISO channel grid from named input features.

    Args:
        channels: Hidden convolution width.
        blocks: Number of residual blocks.
        input_contract: Built-in feature contract used when ``feature_spec`` is
            omitted. The positional argument is retained for old callers.
        use_film: Whether context features condition each residual stage.
        feature_spec: Explicit feature contract, including custom additive
            features loaded from JSON.
    """

    def __init__(
        self,
        channels: int = 32,
        blocks: int = 4,
        input_contract: str = NORMALIZED_FEATURE_SPEC.contract,
        use_film: bool = True,
        *,
        feature_spec: FeatureSpec | None = None,
    ) -> None:
        super().__init__()
        if channels < 1 or blocks < 1:
            raise ValueError("channels and blocks must be positive.")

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
        # Linear interpolation is the physical baseline; clamping extends the
        # nearest pilot outside the observed interval.
        alpha = (
            (torch.arange(NUM_SYMBOLS).float() - first_pilot) / pilot_span
        ).clamp(0, 1)
        self.register_buffer("alpha", alpha.view(1, 1, 1, -1))

        input_features = len(self.feature_spec.features)
        self.stem = nn.Conv2d(input_features, channels, 1)
        self.blocks = nn.ModuleList(
            SeparableResidualBlock(
                channels, RESIDUAL_DILATIONS[index % len(RESIDUAL_DILATIONS)]
            )
            for index in range(blocks)
        )
        self.film_generators = (
            nn.ModuleList(
                nn.Linear(len(self._context_indices), 2 * channels)
                for _ in range(blocks)
            )
            if use_film
            else nn.ModuleList()
        )
        for generator in self.film_generators:
            # Identity initialization makes FiLM an additive, ablatable change.
            nn.init.zeros_(generator.weight)
            nn.init.zeros_(generator.bias)

        self.head = nn.Conv2d(2 * channels, COMPLEX_COMPONENTS * NUM_SYMBOLS, 1)
        # The model starts at the interpolation baseline and learns corrections.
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

    def _forward_impl(
        self, inputs: Tensor, intermediates: dict[str, Tensor] | None = None
    ) -> Tensor:
        """Run inference and optionally capture values for MATLAB parity tests."""

        self._validate_inputs(inputs)
        features, output_scale = self.preprocessor(inputs)
        hidden = self.stem(features)
        if intermediates is not None:
            intermediates["preprocessed_input"] = features
            intermediates["stem_output"] = hidden

        context = features[:, self._context_indices].mean(dim=(2, 3))
        if intermediates is not None:
            intermediates["context"] = context
        for index, block in enumerate(self.blocks):
            hidden = block(hidden)
            if self.use_film:
                gamma, beta = self.film_generators[index](context).chunk(2, dim=1)
                hidden = hidden * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
            if intermediates is not None:
                intermediates[f"block{index + 1}_output"] = hidden

        # Folding pilot positions into channels avoids applying the main CNN to
        # all fourteen output symbols.
        folded = torch.cat((hidden[..., :1], hidden[..., 1:]), dim=1)
        head_output = self.head(folded)
        correction = head_output.squeeze(-1).reshape(
            -1, COMPLEX_COMPONENTS, NUM_SYMBOLS, inputs.shape[2]
        )
        correction = correction.transpose(2, 3).float()
        baseline = self.baseline(inputs)
        output = baseline + correction * output_scale

        if intermediates is not None:
            intermediates.update(
                folded_output=folded,
                head_output=head_output,
                correction=correction,
                baseline=baseline,
                output=output,
            )
        return output

    def forward(self, inputs: Tensor) -> Tensor:
        """Estimate complex channel coefficients for every output symbol."""

        return self._forward_impl(inputs)

    @torch.inference_mode()
    def forward_with_intermediates(self, inputs: Tensor) -> dict[str, Tensor]:
        """Return output and named intermediate tensors for parity testing."""

        intermediates: dict[str, Tensor] = {}
        self._forward_impl(inputs, intermediates)
        return intermediates


def sample_nmse(prediction: Tensor, target: Tensor) -> Tensor:
    """Return per-example complex NMSE in FP32 with a deep-fade floor."""

    # Real and imaginary mean-squared errors share a factor that cancels in the
    # normalized ratio.
    error = (prediction.float() - target.float()).square().mean((1, 2, 3))
    power = target.float().square().mean((1, 2, 3)).clamp_min(1e-8)
    return error / power


def rotate_channels(
    inputs: Tensor, target: Tensor, feature_spec: FeatureSpec
) -> tuple[Tensor, Tensor]:
    """Apply one random complex phase to LS, SRS, and the clean target."""

    phase = torch.rand(inputs.shape[0], 1, 1, device=inputs.device) * 2 * math.pi
    cosine, sine = phase.cos(), phase.sin()
    inputs, target = inputs.clone(), target.clone()

    input_pairs = []
    for prefix in ("h_ls", "h_srs"):
        real_name, imag_name = f"{prefix}_real", f"{prefix}_imag"
        if real_name in feature_spec.feature_names and imag_name in feature_spec.feature_names:
            input_pairs.append(
                (feature_spec.index(real_name), feature_spec.index(imag_name))
            )
    for real_index, imag_index in input_pairs:
        real = inputs[:, real_index].clone()
        imaginary = inputs[:, imag_index].clone()
        inputs[:, real_index] = real * cosine - imaginary * sine
        inputs[:, imag_index] = real * sine + imaginary * cosine

    target_real, target_imaginary = target[:, 0].clone(), target[:, 1].clone()
    target[:, 0] = target_real * cosine - target_imaginary * sine
    target[:, 1] = target_real * sine + target_imaginary * cosine
    return inputs, target
