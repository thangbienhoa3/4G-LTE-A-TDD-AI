"""Explicit numerical/contract regressions for the isolated v3 experiment."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from data.srs_history_data import load_legacy_holdout, load_raw_archive, synthetic_split
from estimation.channel_ops import build_model_from_checkpoint
from estimation.experiment_srs_history import cpu_session, export_history, run_history, train, validate_seed_splits, cache_teacher_predictions, regression_distillation_loss
from estimation.history_channel_model import HistoryChannelEstimator, load_history_checkpoint
from estimation.srs_history import CONTRACT_FINGERPRINT, pack_observations, scatter_srs, validate_inputs


class HistoryContractTests(unittest.TestCase):
    """Check physical units, sparse coordinates and fail-fast boundary rules."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = synthetic_split(4, 72, 9100000)

    def test_comb_coordinates_and_partial_overlap(self):
        values, mask = scatter_srs(np.arange(98, 114, 2), np.arange(8).astype(np.complex64), 100, 12)
        np.testing.assert_array_equal(np.flatnonzero(mask), [0, 2, 4, 6, 8, 10])
        np.testing.assert_array_equal(values[::2], np.arange(1, 7))

    def test_hopping_uses_absolute_frequency(self):
        _, first = scatter_srs(np.array([100, 102]), np.ones(2, np.complex64), 100, 12)
        _, second = scatter_srs(np.array([108, 110]), np.ones(2, np.complex64), 100, 12)
        np.testing.assert_array_equal(np.flatnonzero(first), [0, 2])
        np.testing.assert_array_equal(np.flatnonzero(second), [8, 10])

    def test_no_overlap_is_missing_not_zero_channel(self):
        values, mask = scatter_srs(np.array([10, 12]), np.ones(2, np.complex64), 100, 12)
        self.assertEqual(float(mask.sum()), 0)
        self.assertEqual(float(np.abs(values).sum()), 0)
        values, mask = scatter_srs(np.array([100]), np.zeros(1, np.complex64), 100, 12)
        self.assertEqual(float(mask[0]), 1)
        self.assertEqual(float(abs(values[0])), 0)

    def test_reject_duplicate_or_fractional_coordinates(self):
        for indices in (np.array([1, 1]), np.array([1., 2.])):
            with self.assertRaises(ValueError):
                scatter_srs(indices, np.ones(2, np.complex64), 0, 12)

    def test_total_complex_noise_not_per_iq_variance(self):
        rng = np.random.default_rng(23)
        n = rng.normal(0, .1, 200000) + 1j * rng.normal(0, .1, 200000)
        self.assertAlmostEqual(float(np.mean(abs(n) ** 2)), .02, delta=.0002)

    def test_shared_amplitude_and_power_scaling(self):
        h = np.full((1, 1, 2, 12), 3 + 4j, np.complex64)
        srs = np.full((1, 1, 12), 6 + 8j, np.complex64)
        packed = pack_observations(h, 1, srs, 1, 2, np.array([[30]]))
        self.assertAlmostEqual(float(packed.scale.item()), 5)
        self.assertAlmostEqual(float(packed.dmrs[0, 0, 2, 0, 0]), 1 / 25)
        self.assertAlmostEqual(float(packed.dmrs[0, 0, 3, 0, 0]), 24 / 25)
        self.assertAlmostEqual(float(packed.srs[0, 0, 3, 0]), 2 / 25)
        self.assertAlmostEqual(float(packed.srs[0, 0, 4, 0]), 98 / 25, places=5)

    def test_zero_channel_and_noise_have_finite_floor(self):
        packed = pack_observations(np.zeros((1, 1, 2, 12), np.complex64), 0,
                                   np.zeros((1, 1, 12), np.complex64), 0, 0,
                                   np.zeros((1, 1), np.float32))
        validate_inputs(*packed.model_args())
        self.assertGreater(float(packed.scale.item()), 0)

    def test_reject_old_history_negative_variance_nan_and_wrong_dtype(self):
        for kind in ("old_history", "noise", "nan", "dtype", "mask", "shape"):
            args = [v.clone() for v in self.data.inputs.model_args()]
            if kind == "old_history": args[1] = torch.zeros(4, 1, 4, 6, 72)
            if kind == "noise": args[0][0, 0, 2, 0, 0] = -1
            if kind == "nan": args[0][0, 0, 0, 0, 0] = float("nan")
            if kind == "dtype": args[0] = args[0].double()
            if kind == "mask": args[1][0, 0, 2, 0] = .5
            if kind == "shape": args[2] = args[2].squeeze(-1)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_inputs(*args)

    def test_same_seed_reproduces_entire_trajectory_and_inputs(self):
        replay = synthetic_split(4, 72, 9100000)
        for a, b in zip(self.data.inputs.model_args(), replay.inputs.model_args()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(self.data.target, replay.target, rtol=0, atol=0)

    def test_train_val_seed_overlap_fails_before_training(self):
        with self.assertRaisesRegex(ValueError, "seeds overlap"):
            train(HistoryChannelEstimator(), self.data, self.data, None)

    def test_all_split_pairs_are_checked_before_optimization(self):
        validate_seed_splits([1], [2], [3])
        for groups in (([1], [1], [3]), ([1], [2], [1]), ([1], [2], [2])):
            with self.assertRaises(ValueError):
                validate_seed_splits(*groups)

    def test_raw_archive_roundtrip_and_split_guard(self):
        dmrs, srs, fd = self.data.inputs.model_args()
        h_dmrs = (dmrs[:, :, 0] + 1j * dmrs[:, :, 1]).numpy()
        h_srs = (srs[:, :, 0] + 1j * srs[:, :, 1]).numpy()
        target = (self.data.target[:, :, 0] + 1j * self.data.target[:, :, 1]).numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.npz"
            np.savez(path, h_dmrs=h_dmrs, noise_dmrs=dmrs[:, :, 2].numpy(),
                     h_srs=h_srs, srs_mask=srs[:, :, 2].numpy(),
                     noise_srs=srs[:, :, 3].numpy(), doppler_hz=fd.numpy(), target=target,
                     trajectory_id=np.asarray(self.data.trajectory_ids), legacy_reference_noise=np.ones(4),
                     split="train", contract_fingerprint=CONTRACT_FINGERPRINT)
            restored = load_raw_archive(path, "train")
            torch.testing.assert_close(restored.inputs.dmrs, dmrs, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(restored.target, self.data.target, atol=2e-6, rtol=2e-6)
            with self.assertRaisesRegex(ValueError, "split or contract"):
                load_raw_archive(path, "test")


class HistoryModelTests(unittest.TestCase):
    """Check mathematical invariants, actual gradients and runtime parity."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        cls.data = synthetic_split(2, 72, 9200000)

    def test_fresh_model_matches_independent_linear_baseline(self):
        model = HistoryChannelEstimator().eval()
        prediction = model(*self.data.inputs.model_args())
        pilot = self.data.inputs.dmrs[:, :, :2].transpose(-1, -2)
        alpha = np.clip((np.arange(14) - 3) / 7, 0, 1)
        expected = pilot[..., :1].numpy() * (1 - alpha) + pilot[..., 1:].numpy() * alpha
        np.testing.assert_allclose(prediction.detach().numpy(), expected, atol=3e-7)

    def test_masked_values_do_not_affect_prediction(self):
        model = HistoryChannelEstimator().eval()
        torch.nn.init.normal_(model.head.weight, std=.02)
        dmrs, srs, fd = self.data.inputs.model_args()
        changed = srs.clone()
        missing = changed[:, :, 2] == 0
        for feature in (0, 1, 3, 4):
            changed[:, :, feature][missing] = 10000
        torch.testing.assert_close(model(dmrs, srs, fd), model(dmrs, changed, fd), atol=0, rtol=0)

    def test_missing_srs_keeps_dmrs_and_is_not_zero_channel(self):
        model = HistoryChannelEstimator().eval()
        torch.nn.init.normal_(model.head.weight, std=.02)
        dmrs, srs, fd = self.data.inputs.model_args()
        before = dmrs.clone()
        missing = torch.zeros_like(srs)
        changed = missing.clone()
        changed[:, :, [0, 1, 3, 4]] = 123
        torch.testing.assert_close(model(dmrs, missing, fd), model(dmrs, changed, fd), atol=0, rtol=0)
        torch.testing.assert_close(dmrs, before, atol=0, rtol=0)
        measured_zero = missing.clone()
        measured_zero[:, :, 2] = 1
        self.assertFalse(torch.equal(model.srs_features(missing[:, 0]), model.srs_features(measured_zero[:, 0])))

    def test_mixed_availability_batch_has_no_cross_sample_effect(self):
        model = HistoryChannelEstimator().eval()
        torch.nn.init.normal_(model.head.weight, std=.02)
        dmrs, srs, fd = self.data.inputs.model_args()
        srs = srs.clone(); srs[0] = 0
        together = model(dmrs, srs, fd)
        separate = torch.cat([model(dmrs[i:i+1], srs[i:i+1], fd[i:i+1]) for i in range(2)])
        torch.testing.assert_close(together, separate, atol=1e-6, rtol=1e-6)

    def test_kd_uses_truth_energy_and_never_backprops_teacher(self):
        prediction = torch.full((2, 1, 2, 12, 14), 2., requires_grad=True)
        truth = torch.ones_like(prediction)
        teacher = torch.full_like(prediction, 1.5, requires_grad=True)
        loss, truth_loss, kd = regression_distillation_loss(prediction, truth, teacher, .3)
        self.assertAlmostEqual(float(truth_loss), 1.)
        self.assertAlmostEqual(float(kd), .25)
        self.assertAlmostEqual(float(loss.detach()), 1.075, places=6)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_teacher_cache_matches_missing_srs_and_freezes_teacher(self):
        checkpoint = torch.load('artifacts/models/best.pt', map_location='cpu', weights_only=True)
        teacher, _ = build_model_from_checkpoint(checkpoint)
        present, missing = cache_teacher_predictions(teacher, self.data, 2)
        self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
        self.assertFalse(teacher.training)
        x = self.data.legacy.clone(); x[:, 2:4] = 0; x[:, 6] = 0
        with torch.no_grad():
            expected = teacher(x)[:, None]
        torch.testing.assert_close(missing, expected)
        self.assertEqual(present.shape, self.data.target.shape)

    def test_kd_training_smoke_preserves_teacher(self):
        teacher, _ = build_model_from_checkpoint(torch.load('artifacts/models/best.pt', map_location='cpu', weights_only=True))
        before = copy.deepcopy(teacher.state_dict())
        model = HistoryChannelEstimator()
        args = SimpleNamespace(learning_rate=.001, seed=7, batch_size=2, epochs=1,
            freeze_epochs=0, patience=2, max_train_seconds=60, kd_weight=.3, srs_dropout=.5)
        result, _ = train(model, self.data, synthetic_split(2, 72, 9300000), args, teacher)
        self.assertGreater(result['teacher_cache_bytes'], 0)
        self.assertGreater(result['history'][0]['train_kd'], 0)
        for name, tensor in teacher.state_dict().items():
            torch.testing.assert_close(tensor, before[name], atol=0, rtol=0)

    def test_missing_srs_still_trains_dmrs_path(self):
        model = HistoryChannelEstimator().train()
        dmrs, srs, fd = self.data.inputs.model_args()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        before = model.head.weight.detach().clone()
        loss = (model(dmrs, torch.zeros_like(srs), fd) - self.data.target).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(before, model.head.weight))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_cuda_training_and_cpu_export_roundtrip(self):
        model = HistoryChannelEstimator().cuda()
        validation = synthetic_split(2, 72, 9300000)
        args = SimpleNamespace(learning_rate=.001, seed=7, batch_size=2, epochs=1,
                               freeze_epochs=0, patience=2, max_train_seconds=60)
        result, _ = train(model, self.data, validation, args)
        self.assertEqual(result["device"], "cuda:0")
        self.assertGreater(result["peak_cuda_allocated_bytes"], 0)
        model.cpu().eval()
        self.assertTrue(torch.isfinite(model(*self.data.inputs.model_args())).all())

    def test_warm_start_keeps_legacy_weights_unchanged(self):
        checkpoint = torch.load("artifacts/models/best_student.pt", map_location="cpu", weights_only=True)
        legacy, _ = build_model_from_checkpoint(checkpoint)
        before = copy.deepcopy(legacy.state_dict())
        model = HistoryChannelEstimator()
        model.initialize_from_student(legacy)
        for key, value in legacy.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertEqual(float(model.stem.weight[:, 2:4].detach().abs().sum()), 0)
        self.assertEqual(float(model.film_generator.weight[:, :2].detach().abs().sum()), 0)

    def test_checkpoint_roundtrip_and_legacy_rejection(self):
        model = HistoryChannelEstimator().eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"model": model.state_dict(), "contract_fingerprint": CONTRACT_FINGERPRINT,
                        "config": {"channels": 16, "blocks": 3, "model_variant": "srs_history_v3"}}, path)
            loaded = load_history_checkpoint(str(path))
            torch.testing.assert_close(model(*self.data.inputs.model_args()), loaded(*self.data.inputs.model_args()), atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            load_history_checkpoint("artifacts/models/best_student.pt")

    def test_onnx_dynamic_batch_rx_frequency_and_fingerprint(self):
        model = HistoryChannelEstimator().eval()
        torch.nn.init.normal_(model.head.weight, std=.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            export_history(model, self.data.inputs.model_args(), path)
            session = cpu_session(path)
            for width in (72, 144, 300, 600, 1200):
                dmrs = torch.zeros(3, 2, 4, 2, width)
                srs = torch.zeros(3, 2, 5, width)
                fd = torch.ones(3, 1) * 30
                torch.testing.assert_close(model(dmrs, srs, fd), run_history(session, (dmrs, srs, fd)), atol=1e-5, rtol=1e-5)
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                run_history(cpu_session(Path("artifacts/models/best_student.onnx")), self.data.inputs.model_args())

    def test_actual_legacy_onnx_matches_original_checkpoint(self):
        checkpoint = torch.load("artifacts/models/best_student.pt", map_location="cpu", weights_only=True)
        legacy, _ = build_model_from_checkpoint(checkpoint)
        legacy.eval()
        session = cpu_session(Path("artifacts/models/best_student.onnx"))
        with torch.inference_mode():
            for width in (72, 144, 300, 600, 1200):
                value = self.data.legacy.repeat(1, 1, (width + 71) // 72, 1)[:, :, :width].contiguous()
                actual = session.run(None, {session.get_inputs()[0].name: value.numpy()})[0]
                np.testing.assert_allclose(legacy(value).numpy(), actual, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(Path("data/siso_h5/test_part0001.h5").is_file(), "Historical HDF5 fixture not installed")
    def test_legacy_import_is_test_only_and_does_not_invent_srs_history(self):
        data = load_legacy_holdout(Path("data/siso_h5/test_part0001.h5"), 2)
        self.assertEqual(float(data.inputs.srs.abs().sum()), 0)
        self.assertEqual(data.target.shape, (2, 1, 2, 1200, 14))
        validate_inputs(*data.inputs.model_args())


if __name__ == "__main__":
    unittest.main()
