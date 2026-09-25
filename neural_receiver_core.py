"""Shared model and OFDM system definitions for the neural receiver project.

Importing this module initializes the Sionna simulation configuration, but it
does not start training or evaluation.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sionna.phy
from sionna.phy import Block
from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import Antenna, AntennaArray, CDL
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import BinarySource, Demapper, Mapper
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (
    LMMSEEqualizer,
    LSChannelEstimator,
    RemoveNulledSubcarriers,
    ResourceGrid,
    ResourceGridDemapper,
    ResourceGridMapper,
)
from sionna.phy.utils import ebnodb2no, expand_to_rank, insert_dims


# Reproducibility and compute device. Sionna chooses CUDA when it is available.
sionna.phy.config.seed = 42
device = sionna.phy.config.device

# Channel configuration
carrier_frequency = 3.5e9
delay_spread = 100e-9
cdl_model = "C"
speed = 10.0
ebno_db_min = -5.0
ebno_db_max = 10.0

# OFDM waveform configuration
subcarrier_spacing = 30e3
fft_size = 128
num_ofdm_symbols = 14
dc_null = True
num_guard_carriers = [5, 6]
pilot_pattern = "kronecker"
pilot_ofdm_symbol_indices = [2, 11]

# Modulation, coding, and neural receiver configuration
num_bits_per_symbol = 2
coderate = 0.5
num_conv_channels = 128


stream_manager = StreamManagement(np.array([[1]]), 1)

resource_grid = ResourceGrid(
    num_ofdm_symbols=num_ofdm_symbols,
    fft_size=fft_size,
    subcarrier_spacing=subcarrier_spacing,
    num_tx=1,
    num_streams_per_tx=1,
    dc_null=dc_null,
    pilot_pattern=pilot_pattern,
    pilot_ofdm_symbol_indices=pilot_ofdm_symbol_indices,
    num_guard_carriers=num_guard_carriers,
)

n = int(resource_grid.num_data_symbols * num_bits_per_symbol)
k = int(n * coderate)

ut_antenna = Antenna(
    polarization="single",
    polarization_type="V",
    antenna_pattern="38.901",
    carrier_frequency=carrier_frequency,
)

bs_array = AntennaArray(
    num_rows=1,
    num_cols=1,
    polarization="dual",
    polarization_type="VH",
    antenna_pattern="38.901",
    carrier_frequency=carrier_frequency,
)


class ResidualBlock(nn.Module):
    """Two convolutional layers with normalization and a skip connection."""

    def __init__(self, channels: int):
        super().__init__()
        normalized_shape = [channels, num_ofdm_symbols, fft_size]
        self._layer_norm_1 = nn.LayerNorm(normalized_shape)
        self._conv_1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self._layer_norm_2 = nn.LayerNorm(normalized_shape)
        self._conv_2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        z = self._conv_1(F.relu(self._layer_norm_1(inputs)))
        z = self._conv_2(F.relu(self._layer_norm_2(z)))
        return z + inputs


class NeuralReceiver(nn.Module):
    """Residual convolutional receiver that returns coded-bit LLRs."""

    def __init__(self, channels: int, bits_per_symbol: int):
        super().__init__()
        # Dual-polarized receiver: real + imaginary for two antennas, plus N0.
        self._input_conv = nn.Conv2d(5, channels, kernel_size=3, padding=1)
        self._res_block_1 = ResidualBlock(channels)
        self._res_block_2 = ResidualBlock(channels)
        self._res_block_3 = ResidualBlock(channels)
        self._res_block_4 = ResidualBlock(channels)
        self._output_conv = nn.Conv2d(
            channels, bits_per_symbol, kernel_size=3, padding=1
        )

    def forward(self, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        no = torch.log10(no).view(-1, 1, 1, 1)
        no = no.expand(y.shape[0], 1, y.shape[2], y.shape[3])

        z = torch.cat(
            [
                y.real[:, 0:1],
                y.real[:, 1:2],
                y.imag[:, 0:1],
                y.imag[:, 1:2],
                no,
            ],
            dim=1,
        )
        z = self._input_conv(z)
        z = self._res_block_1(z)
        z = self._res_block_2(z)
        z = self._res_block_3(z)
        z = self._res_block_4(z)
        return self._output_conv(z).permute(0, 2, 3, 1)


class E2ESystem(Block):
    """End-to-end baseline or neural OFDM receiver system."""

    VALID_SYSTEMS = {
        "baseline-perfect-csi",
        "baseline-ls-estimation",
        "neural-receiver",
    }

    def __init__(self, system: str, training: bool = False):
        super().__init__()
        if system not in self.VALID_SYSTEMS:
            raise ValueError(f"Unknown system {system!r}; choose from {self.VALID_SYSTEMS}")

        self._system = system
        self._training = training
        self._binary_source = BinarySource()

        if not training:
            self._encoder = LDPC5GEncoder(k, n)

        self._mapper = Mapper("qam", num_bits_per_symbol)
        self._rg_mapper = ResourceGridMapper(resource_grid)

        cdl = CDL(
            cdl_model,
            delay_spread,
            carrier_frequency,
            ut_antenna,
            bs_array,
            "uplink",
            min_speed=speed,
        )
        self._channel = OFDMChannel(
            cdl, resource_grid, normalize_channel=True, return_channel=True
        )

        if system == "baseline-perfect-csi":
            self._removed_null_subc = RemoveNulledSubcarriers(resource_grid)
        elif system == "baseline-ls-estimation":
            self._ls_est = LSChannelEstimator(resource_grid, interpolation_type="nn")

        if "baseline" in system:
            self._lmmse_equ = LMMSEEqualizer(resource_grid, stream_manager)
            self._demapper = Demapper("app", "qam", num_bits_per_symbol)
        else:
            self._neural_receiver = NeuralReceiver(
                num_conv_channels, num_bits_per_symbol
            ).to(device)
            self._rg_demapper = ResourceGridDemapper(resource_grid, stream_manager)

        if not training:
            self._decoder = LDPC5GDecoder(self._encoder, hard_out=True)

    def forward(self, batch_size: int, ebno_db: torch.Tensor):
        ebno_db = ebno_db.to(device).expand(batch_size)
        no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate)

        if self._training:
            c = self._binary_source([batch_size, 1, 1, n])
        else:
            b = self._binary_source([batch_size, 1, 1, k])
            c = self._encoder(b)

        x_rg = self._rg_mapper(self._mapper(c))
        no_for_channel = expand_to_rank(no, x_rg.ndim)
        y, h = self._channel(x_rg, no_for_channel)

        if self._system == "baseline-perfect-csi":
            h_hat = self._removed_null_subc(h)
            err_var = 0.0
        elif self._system == "baseline-ls-estimation":
            h_hat, err_var = self._ls_est(y, no)

        if "baseline" in self._system:
            x_hat, no_eff = self._lmmse_equ(y, h_hat, err_var, no)
            llr = self._demapper(x_hat, expand_to_rank(no_eff, x_hat.ndim))
        else:
            llr = self._neural_receiver(y.squeeze(1), no)
            llr = self._rg_demapper(insert_dims(llr, 2, 1))
            llr = llr.reshape(batch_size, 1, 1, n)

        if self._training:
            bce = F.binary_cross_entropy_with_logits(
                llr, c.float(), reduction="mean"
            )
            return 1.0 - bce / math.log(2.0)

        return b, self._decoder(llr)


__all__ = [
    "E2ESystem",
    "NeuralReceiver",
    "ResidualBlock",
    "device",
    "ebno_db_min",
    "ebno_db_max",
    "num_conv_channels",
    "num_bits_per_symbol",
    "resource_grid",
    "n",
    "k",
]
