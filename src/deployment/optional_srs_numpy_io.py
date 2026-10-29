"""Reusable NumPy buffers for the optional-SRS V3 observation contract.

No Torch conversion. One batch per call, a fixed (Rx,K) buffer set per worker.
Returned arrays alias owned workspace and are overwritten by the next call;
the caller must finish inference before reusing this object. Small validation
and broadcasting temporaries can still be allocated: this is not zero-allocation.
"""
from __future__ import annotations

import numpy as np


class OptionalSrsNumpyIO:
    """Prepare FP32 V3 features from complex64 receiver observations.

    K is the contiguous allocation width, not the full carrier width. Observations
    must already be associated with the same UE/port/PUSCH and local SC mapping.
    Noise is total complex variance after pilot division in physical channel units.
    This object does not establish association, interpolate SRS, or accept truth.
    Strided observations are supported; FP32 reduction order can produce small
    rounding differences versus a reference that preserves their original layout.
    """

    def __init__(self, subcarriers: int = 300, receivers: int = 1):
        if not isinstance(subcarriers, int) or not isinstance(receivers, int) or min(subcarriers, receivers) < 1:
            raise ValueError("subcarriers and receivers must be positive integers")
        self.subcarriers, self.receivers = subcarriers, receivers
        r, k = receivers, subcarriers
        self.dmrs = np.empty((1, r, 4, 2, k), np.float32)
        self.srs = np.empty((1, r, 5, k), np.float32)
        self.doppler = np.empty((1, 1), np.float32)
        self.scale = np.empty((1, r, 1, 1), np.float32)
        self.output = np.empty((1, r, 2, k, 14), np.float32)
        self.channel = np.empty((1, r, k, 14), np.complex64)
        self.feed = {"dmrs": self.dmrs, "srs": self.srs, "doppler": self.doppler}
        self._dmrs_energy = np.empty((1, r, 2, k), np.float32)
        self._dmrs_work = np.empty_like(self._dmrs_energy)
        self._srs_energy = np.empty((1, r, k), np.float32)
        self._srs_work = np.empty_like(self._srs_energy)
        self._normalized_dmrs = np.empty((1, r, 2, k), np.complex64)
        self._normalized_srs = np.empty((1, r, k), np.complex64)
        self._scale_squared = np.empty_like(self.scale)
        self._power_dmrs = np.empty((1, r, 2, 1), np.float32)
        self._power_srs = np.empty((1, r, 1), np.float32)
        self._count = np.empty_like(self._power_srs)
        self._prepared = False

    def prepare(self, h_dmrs, noise_dmrs, h_srs, srs_mask, noise_srs, doppler_hz):
        """Return aliased input arrays; scale is input-only noisy-DMRS RMS.

        h_dmrs: complex64 [1,R,2,K], h_srs: complex64 [1,R,K]. Noise and binary
        mask broadcast to those shapes. Doppler is [1,1] Hz and nonnegative.
        All observations, including masked SRS entries, must be finite.
        """
        self._prepared = False
        h_dmrs, h_srs = np.asarray(h_dmrs), np.asarray(h_srs)
        if (h_dmrs.shape != self._normalized_dmrs.shape or h_srs.shape != self._normalized_srs.shape
                or h_dmrs.dtype != np.complex64 or h_srs.dtype != np.complex64):
            raise ValueError("Expected complex64 observations with this workspace's [1,R,2,K]/[1,R,K]")
        noise_dmrs = np.broadcast_to(np.asarray(noise_dmrs, np.float32), h_dmrs.shape)
        noise_srs = np.broadcast_to(np.asarray(noise_srs, np.float32), h_srs.shape)
        mask = np.broadcast_to(np.asarray(srs_mask, np.float32), h_srs.shape)
        doppler = np.asarray(doppler_hz, np.float32)
        if doppler.shape != (1, 1):
            raise ValueError("Doppler must have shape [1,1] in Hz")
        if any(not np.isfinite(v).all() for v in (h_dmrs, h_srs, noise_dmrs, noise_srs, mask, doppler)):
            raise ValueError("Observations and metadata must be finite")
        if (noise_dmrs < 0).any() or (noise_srs < 0).any() or (doppler < 0).any():
            raise ValueError("Noise and Doppler must be nonnegative")
        if ((mask != 0) & (mask != 1)).any():
            raise ValueError("SRS mask must be binary")

        np.abs(h_dmrs, out=self._dmrs_energy)
        np.square(self._dmrs_energy, out=self._dmrs_energy)
        np.mean(self._dmrs_energy, axis=(2, 3), keepdims=True, out=self._scale_squared)
        np.maximum(self._scale_squared, np.float32(1e-8), out=self._scale_squared)
        np.sqrt(self._scale_squared, out=self.scale)
        np.subtract(self._dmrs_energy, noise_dmrs, out=self._dmrs_work)
        np.mean(self._dmrs_work, axis=-1, keepdims=True, out=self._power_dmrs)
        np.maximum(self._power_dmrs, 0, out=self._power_dmrs)
        np.divide(h_dmrs, self.scale, out=self._normalized_dmrs)
        self.dmrs[:, :, 0] = self._normalized_dmrs.real
        self.dmrs[:, :, 1] = self._normalized_dmrs.imag
        np.divide(noise_dmrs, self._scale_squared, out=self.dmrs[:, :, 2])
        np.divide(self._power_dmrs, self._scale_squared, out=self._power_dmrs)
        self.dmrs[:, :, 3] = self._power_dmrs

        np.abs(h_srs, out=self._srs_energy)
        np.square(self._srs_energy, out=self._srs_energy)
        np.subtract(self._srs_energy, noise_srs, out=self._srs_work)
        np.multiply(self._srs_work, mask, out=self._srs_work)
        np.sum(mask, axis=-1, keepdims=True, out=self._count)
        np.maximum(self._count, 1, out=self._count)
        np.sum(self._srs_work, axis=-1, keepdims=True, out=self._power_srs)
        np.divide(self._power_srs, self._count, out=self._power_srs)
        np.maximum(self._power_srs, 0, out=self._power_srs)
        np.divide(h_srs, self.scale[:, :, 0], out=self._normalized_srs)
        np.multiply(self._normalized_srs.real, mask, out=self.srs[:, :, 0])
        np.multiply(self._normalized_srs.imag, mask, out=self.srs[:, :, 1])
        self.srs[:, :, 2] = mask
        np.divide(noise_srs, self._scale_squared[:, :, 0], out=self.srs[:, :, 3])
        np.multiply(self.srs[:, :, 3], mask, out=self.srs[:, :, 3])
        np.divide(self._power_srs, self._scale_squared[:, :, 0], out=self._power_srs)
        np.multiply(self._power_srs, mask, out=self.srs[:, :, 4])
        self.doppler[:] = doppler
        if any(not np.isfinite(v).all() for v in (self.dmrs, self.srs, self.scale)):
            raise ValueError("Non-finite normalized features or scale")
        self._prepared = True
        return self.feed

    def restore(self, prediction=None):
        """Return aliased complex channel [1,R,K,14] in physical amplitude units."""
        if not self._prepared:
            raise ValueError("Prepare valid observations before restoring output")
        y = self.output if prediction is None else np.asarray(prediction)
        if y.shape != self.output.shape or y.dtype != np.float32 or not np.isfinite(y).all():
            raise ValueError("Expected finite FP32 normalized channel output")
        np.multiply(y[:, :, 0], self.scale, out=self.channel.real)
        np.multiply(y[:, :, 1], self.scale, out=self.channel.imag)
        if not np.isfinite(self.channel).all():
            raise ValueError("Non-finite restored channel")
        return self.channel
