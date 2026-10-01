"""Regression tests for the compact distilled SISO estimator."""

from pathlib import Path
import sys
import unittest

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from channel_contract import NORMALIZED_FEATURE_SPEC, NUM_PILOTS  # noqa: E402
from channel_ops import build_model_from_checkpoint  # noqa: E402
from compact_channel_model import (  # noqa: E402
    COMPACT_MODEL_VARIANT,
    CompactSISOChannelEstimator,
)


class CompactEstimatorTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(19)
        self.inputs = torch.randn(
            2, len(NORMALIZED_FEATURE_SPEC.features), 48, NUM_PILOTS
        )

    def test_default_uses_one_film_linear_and_starts_at_baseline(self) -> None:
        model = CompactSISOChannelEstimator()

        film_linears = [
            module
            for name, module in model.named_modules()
            if "film" in name and isinstance(module, nn.Linear)
        ]

        self.assertEqual(len(film_linears), 1)
        self.assertEqual(film_linears[0].out_features, 3 * 2 * 16)
        torch.testing.assert_close(model(self.inputs), model.baseline(self.inputs))

    def test_batch_norm_fusion_preserves_eval_output(self) -> None:
        model = CompactSISOChannelEstimator(channels=4, blocks=2).eval()
        expected = model(self.inputs)

        fused = model.fused_for_inference()

        self.assertTrue(all(isinstance(block.norm, nn.Identity) for block in fused.blocks))
        torch.testing.assert_close(fused(self.inputs), expected, rtol=1e-5, atol=1e-6)

    def test_shared_checkpoint_loader_reconstructs_compact_variant(self) -> None:
        model = CompactSISOChannelEstimator(channels=4, blocks=2).eval()
        checkpoint = {
            "model": model.state_dict(),
            "config": {
                "model_variant": COMPACT_MODEL_VARIANT,
                "channels": 4,
                "blocks": 2,
                "film": True,
                "normalization": "batch",
                "activation": "relu",
            },
            "feature_spec": NORMALIZED_FEATURE_SPEC.to_dict(),
            "feature_spec_fingerprint": NORMALIZED_FEATURE_SPEC.fingerprint,
        }

        restored, feature_spec = build_model_from_checkpoint(checkpoint)
        restored.eval()

        self.assertIsInstance(restored, CompactSISOChannelEstimator)
        self.assertEqual(feature_spec.fingerprint, NORMALIZED_FEATURE_SPEC.fingerprint)
        torch.testing.assert_close(restored(self.inputs), model(self.inputs))


if __name__ == "__main__":
    unittest.main()

