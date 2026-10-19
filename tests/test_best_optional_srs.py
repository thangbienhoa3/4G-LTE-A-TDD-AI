"""Regression checks for best backbone transfer and missing-SRS semantics."""
import unittest
from pathlib import Path
import tempfile

import torch

from data.srs_history_data import synthetic_split
from estimation.best_optional_srs import BestOptionalSRS, load_best_optional
from estimation.channel_model import SISOChannelEstimator
from estimation.srs_history import CONTRACT_FINGERPRINT
from estimation.observation_augmentation import augment_observations


class BestOptionalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3)
        self.best = SISOChannelEstimator(8, 2, "lte_h5_v2").eval()
        # Nonzero head exercises the transferred features rather than baseline alone.
        torch.nn.init.normal_(self.best.head.weight, std=.02)
        self.model = BestOptionalSRS(self.best).eval()
        self.data = synthetic_split(3, 72, 7000000)

    def test_transfer_preserves_backbone_and_original(self):
        for name, value in self.best.blocks.state_dict().items():
            torch.testing.assert_close(value, self.model.blocks.state_dict()[name], rtol=0, atol=0)
        torch.testing.assert_close(self.best.head.weight, self.model.head.weight, rtol=0, atol=0)
        self.assertIsNot(self.best.blocks[0], self.model.blocks[0])

    def test_augmentation_preserves_scale_masks_and_target_independence(self):
        d, s, _ = self.data.inputs.model_args()
        y = self.data.target
        original = d.clone()
        generator = lambda: torch.Generator().manual_seed(12)
        da, sa, ya = augment_observations(d, s, y, generator(), max_noise_db=3, phase=True)
        db, sb, _ = augment_observations(d, s, y * 2, generator(), max_noise_db=3, phase=True)
        torch.testing.assert_close(da, db, rtol=0, atol=0)
        torch.testing.assert_close(sa, sb, rtol=0, atol=0)
        torch.testing.assert_close(d, original, rtol=0, atol=0)
        torch.testing.assert_close(da[:, :, :2].square().sum(2).mean((2, 3)), torch.ones(d.shape[:2]))
        torch.testing.assert_close(sa[:, :, 2], s[:, :, 2], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(ya).all())
        # A pure phase rotation must leave observation/target energy unchanged.
        dp, sp, yp = augment_observations(d, s, y, generator(), phase=True)
        torch.testing.assert_close(dp[:, :, :2].square().sum(2), d[:, :, :2].square().sum(2))
        torch.testing.assert_close(yp.square().sum(2), y.square().sum(2))

    def test_masked_values_and_batch_independence(self):
        d, s, f = self.data.inputs.model_args()
        d_before = d.clone()
        absent = torch.zeros_like(s)
        dirty = absent.clone()
        dirty[:, :, :2] = 50
        dirty[:, :, 3:] = 100
        with torch.inference_mode():
            expected = self.model(d, absent, f)
            torch.testing.assert_close(expected, self.model(d, dirty, f), rtol=0, atol=0)
            mixed = s.clone()
            mixed[1] = 0
            torch.testing.assert_close(self.model(d, mixed, f)[1:2], expected[1:2], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(d, d_before, rtol=0, atol=0)

    def test_missing_srs_backpropagates_and_roundtrips(self):
        d, s, f = self.data.inputs.model_args()
        self.model(d, torch.zeros_like(s), f).square().mean().backward()
        self.assertGreater(float(self.model.stem.weight.grad.abs().sum()), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"model_variant": "best_optional_srs", "contract_fingerprint": CONTRACT_FINGERPRINT,
                        "model": self.model.state_dict(), "backbone_checkpoint": {
                            "model": self.best.state_dict(), "input_contract": "lte_h5_v2", "config": {"channels": 8, "blocks": 2,
                            "film": True, "input_contract": "lte_h5_v2"}}}, path)
            restored = load_best_optional(path)
            with torch.inference_mode():
                torch.testing.assert_close(restored(d, s, f), self.model(d, s, f), rtol=0, atol=0)
