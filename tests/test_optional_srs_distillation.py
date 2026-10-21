"""Adversarial acceptance gates, teacher isolation, KD units and ONNX contracts."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from data.srs_history_data import synthetic_split
from estimation.best_optional_srs import BestOptionalSRS
from estimation.channel_model import SISOChannelEstimator
from estimation.distill_optional_srs import (cache_optional_teacher, cohort_masks, relative_gate,
    train_candidate, validation_ratios, weighted_distillation_loss)
from estimation.experiment_srs_history import cpu_session, export_history, regression_distillation_loss
from estimation.optional_srs_student import OptionalSRSStudent, load_optional_student
from estimation.srs_history import CONTRACT_FINGERPRINT


class OptionalDistillationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(101)
        self.teacher = BestOptionalSRS(SISOChannelEstimator(8, 2, "lte_h5_v2")).eval()
        torch.nn.init.normal_(self.teacher.head.weight, std=.01)
        self.data = synthetic_split(4, 72, 7100000)
        self.data.provenance["split"] = "train"

    def test_relative_gate_boundary_is_linear_one_percent(self):
        self.assertTrue(relative_gate([1.01, 1.01], [1., 1.])["passed"])
        self.assertFalse(relative_gate([1.010001, 1.010001], [1., 1.])["passed"])
        # Ratio of paired means differs radically from mean of sample ratios.
        result = relative_gate([.002, 1.], [.001, 1.])
        self.assertLess(result["relative_nmse_increase"], .01)

    def test_nonfinite_negative_empty_or_misaligned_metrics_fail_closed(self):
        for a, b in (([], []), ([np.nan], [1]), ([np.inf], [1]), ([-1], [1]),
                     ([1], [0]), ([1, 2], [1]), ([1], [-1])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                relative_gate(a, b)

    def test_cluster_bootstrap_keeps_seed_dependence_and_pairing(self):
        reference = np.repeat([1., 2., 4.], 8)
        result = relative_gate(reference * .99, reference, seeds=np.repeat([1, 2, 3], 8))
        np.testing.assert_allclose(result["ci95_relative_increase"], [-.01, -.01], atol=1e-14)
        self.assertEqual(result["independent_seeds"], 3)
        self.assertTrue(result["passed"])
        with self.assertRaises(ValueError):
            relative_gate([1., 1.], [1., 1.], seeds=[1, 1])

    def test_confidence_can_fail_despite_point_estimate_pass(self):
        result = relative_gate([.98, 1.03], [1., 1.], seeds=[1, 2])
        self.assertTrue(result["point_pass"])
        self.assertFalse(result["confidence_pass"])
        self.assertFalse(result["passed"])

    def test_stress_cohorts_use_predeclared_bins_and_reject_bad_metadata(self):
        groups = ["profile0/fd0/snr-5", "profile1/fd30/snr0", "profile2/fd100/snr25", "profile0/fd300/snr30"]
        masks = cohort_masks(groups)
        # Every row belongs to one profile, one SNR bin, and one Doppler bin.
        np.testing.assert_array_equal(np.stack(list(masks.values())).sum(0), np.full(4, 3))
        np.testing.assert_array_equal(masks["doppler_hz/[30,100)"], [False, True, False, False])
        with self.assertRaises(ValueError):
            cohort_masks(["arbitrary"])
        with self.assertRaises(ValueError):
            cohort_masks(["profile1/fdnan/snr0"])

    def test_cohort_objective_catches_regression_hidden_by_global_mean(self):
        reference = {"no_srs": np.ones(100)}
        errors = {"no_srs": np.r_[np.full(2, 1.2), np.full(98, .9)]}
        mask = np.arange(100) < 2
        self.assertLess(max(validation_ratios(errors, reference).values()), 1.01)
        self.assertAlmostEqual(max(validation_ratios(errors, reference, {"hard": mask}).values()), 1.2)

    def test_hard_case_kd_has_per_row_weights_and_detached_teacher(self):
        target = torch.ones(2, 1, 2, 12, 14)
        prediction = torch.full_like(target, .9, requires_grad=True)
        teacher = torch.full_like(target, 1.1, requires_grad=True)
        weights = torch.tensor([1., 10.], requires_grad=True)
        loss, truth, kd = weighted_distillation_loss(prediction, target, teacher, weights)
        self.assertAlmostEqual(float(truth), .01, places=6)
        self.assertAlmostEqual(float(kd), .04, places=6)
        self.assertAlmostEqual(float(loss.detach()), .23, places=6)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNone(weights.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_new_teacher_cache_matches_both_availability_states_and_units(self):
        before = copy.deepcopy(self.teacher.state_dict())
        cache = cache_optional_teacher(self.teacher, self.data, 2)
        d, s, f = self.data.inputs.model_args()
        with torch.inference_mode():
            for actual, available in zip(cache, (s, torch.zeros_like(s))):
                torch.testing.assert_close(actual, self.teacher(d, available, f))
                self.assertFalse(actual.requires_grad)
                self.assertEqual(actual.dtype, torch.float32)
        self.assertFalse(any(p.requires_grad for p in self.teacher.parameters()))
        for key, value in before.items():
            torch.testing.assert_close(value, self.teacher.state_dict()[key], atol=0, rtol=0)

    def test_cache_rejects_validation_and_test_targets(self):
        for split in ("val", "test", "unknown"):
            self.data.provenance["split"] = split
            with self.assertRaisesRegex(ValueError, "training split"):
                cache_optional_teacher(self.teacher, self.data, 2)

    def test_pruning_does_not_mutate_teacher_and_full_width_is_exact(self):
        before = copy.deepcopy(self.teacher.state_dict())
        for width in (4, 8):
            student = OptionalSRSStudent(width, 2, "group").eval()
            student.initialize_from_teacher(self.teacher)
            if width == 8:
                with torch.inference_mode():
                    torch.testing.assert_close(student(*self.data.inputs.model_args()),
                                               self.teacher(*self.data.inputs.model_args()), atol=0, rtol=0)
        for key, value in before.items():
            torch.testing.assert_close(value, self.teacher.state_dict()[key], atol=0, rtol=0)

    def test_bn_folding_preserves_prediction_and_training_checkpoint(self):
        for norm in ("batch", "flat"):
            model = OptionalSRSStudent(8, 2, norm).eval()
            torch.nn.init.normal_(model.head.weight, std=.02)
            for block in model.blocks:
                block.norm.running_mean.normal_(std=.1)
                block.norm.running_var.uniform_(.2, 2.)
            fused = model.fused_for_inference()
            self.assertIsInstance(model.blocks[0].norm, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
            self.assertIsInstance(fused.blocks[0].norm, torch.nn.Identity)
            with torch.inference_mode():
                torch.testing.assert_close(fused(*self.data.inputs.model_args()), model(*self.data.inputs.model_args()), atol=1e-6, rtol=1e-5)

    def test_flat_pruning_preserves_donor_and_full_width_prediction(self):
        for norm in ("flat", "flat_group"):
            donor = OptionalSRSStudent(8, 2, norm).eval()
            torch.nn.init.normal_(donor.head.weight, std=.02)
            before = copy.deepcopy(donor.state_dict())
            for width in (4, 8):
                student = OptionalSRSStudent(width, 2, norm).eval()
                student.initialize_from_flat_student(donor)
                with torch.inference_mode():
                    result = student(*self.data.inputs.model_args())
                    self.assertTrue(torch.isfinite(result).all())
                    if width == 8:
                        torch.testing.assert_close(result, donor(*self.data.inputs.model_args()), atol=0, rtol=0)
            for key, value in before.items():
                torch.testing.assert_close(value, donor.state_dict()[key], atol=0, rtol=0)

    def test_nonlinear_context_upgrade_preserves_mapping_and_strict_checkpoint(self):
        model = OptionalSRSStudent(8, 2, "flat").eval()
        torch.nn.init.normal_(model.head.weight, std=.02)
        torch.nn.init.normal_(model.film_generator.weight, std=.03)
        with torch.inference_mode():
            before = model(*self.data.inputs.model_args())
        model.add_nonlinear_context(8)
        with torch.inference_mode():
            torch.testing.assert_close(model(*self.data.inputs.model_args()), before, atol=1e-6, rtol=1e-5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "context.pt"
            torch.save({"model_variant": "optional_srs_student", "contract_fingerprint": CONTRACT_FINGERPRINT,
                "architecture": {"channels": 8, "blocks": 2, "normalization": "flat", "context_hidden": 8},
                "model": model.state_dict()}, path)
            restored = load_optional_student(path)
            with torch.inference_mode():
                torch.testing.assert_close(restored(*self.data.inputs.model_args()), model(*self.data.inputs.model_args()), atol=0, rtol=0)
            onnx_path = Path(tmp) / "context.onnx"
            export_history(model.fused_for_inference(), self.data.inputs.model_args(), onnx_path)
            session = cpu_session(onnx_path)
            feeds = {name: value.contiguous().numpy() for name, value in zip(("dmrs", "srs", "doppler"), self.data.inputs.model_args())}
            with torch.inference_mode():
                np.testing.assert_allclose(session.run(None, feeds)[0], model(*self.data.inputs.model_args()).numpy(), atol=1e-5, rtol=1e-5)
            # Change B*R as well as B/R individually; N=4 alone would miss a
            # traced fixed-size reshape inside the nonlinear context branch.
            for batch, rx in ((1, 1), (1, 3), (3, 2)):
                data = synthetic_split(batch, 300, 7400000)
                d, s, f = data.inputs.model_args()
                d = d.expand(-1, rx, -1, -1, -1)
                s = s.expand(-1, rx, -1, -1)
                for available in (s, torch.zeros_like(s)):
                    feed = {k: v.contiguous().numpy() for k, v in zip(("dmrs", "srs", "doppler"), (d, available, f))}
                    with torch.inference_mode():
                        np.testing.assert_allclose(session.run(None, feed)[0], model(d, available, f).numpy(), atol=1e-5, rtol=1e-5)

    def test_kd_stop_gradient_and_shared_truth_energy(self):
        target = self.data.target
        prediction = (target * .9).clone().requires_grad_(True)
        teacher = (target * 1.1).clone().requires_grad_(True)
        loss, truth, kd = regression_distillation_loss(prediction, target, teacher, 1.)
        self.assertAlmostEqual(float(truth), .01, places=6)
        self.assertAlmostEqual(float(kd), .04, places=6)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_masked_values_missing_srs_batch_and_rx_independence(self):
        for norm in ("batch", "group", "flat", "flat_group"):
            model = OptionalSRSStudent(4, 2, norm).eval()
            torch.nn.init.normal_(model.head.weight, std=.02)
            d, s, f = (v.clone() for v in self.data.inputs.model_args())
            d_before = d.clone()
            s[::2] = 0
            dirty = s.clone()
            mask = dirty[:, :, 2] == 0
            for plane in (0, 1, 3, 4):
                dirty[:, :, plane][mask] = 1e4
            with torch.inference_mode():
                expected = model(d, s, f)
                torch.testing.assert_close(model(d, dirty, f), expected, atol=0, rtol=0)
                separate = torch.cat([model(d[i:i+1], s[i:i+1], f[i:i+1]) for i in range(4)])
                torch.testing.assert_close(expected, separate, atol=1e-6, rtol=1e-5)
                rx = model(d.expand(-1, 2, -1, -1, -1), s.expand(-1, 2, -1, -1), f)
                torch.testing.assert_close(rx[:, 0], rx[:, 1], atol=0, rtol=0)
            torch.testing.assert_close(d, d_before, atol=0, rtol=0)

    def test_dynamic_onnx_parity_all_supported_widths_and_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for norm in ("batch", "group", "flat", "flat_group"):
                model = OptionalSRSStudent(4, 2, norm).eval()
                torch.nn.init.normal_(model.head.weight, std=.02)
                model = model.fused_for_inference()
                path = Path(tmp) / f"{norm}.onnx"
                export_history(model, self.data.inputs.model_args(), path)
                session = cpu_session(path)
                self.assertEqual(session.get_modelmeta().custom_metadata_map["contract_fingerprint"], CONTRACT_FINGERPRINT)
                for k in (72, 180, 300, 600, 900, 1200):
                    data = synthetic_split(2, min(k, 600), 7200000)
                    d, s, f = data.inputs.model_args()
                    # Repetition tests shapes only; it is not new waveform data.
                    repeats = (k + d.shape[-1] - 1) // d.shape[-1]
                    d = d.repeat(1, 2, 1, 1, repeats)[..., :k]
                    s = s.repeat(1, 2, 1, repeats)[..., :k]
                    for available in (s, torch.zeros_like(s)):
                        with torch.inference_mode():
                            expected = model(d, available, f).numpy()
                        actual = session.run(None, dict(zip(("dmrs", "srs", "doppler"),
                            (v.contiguous().numpy() for v in (d, available, f)))))[0]
                        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    def test_training_smoke_writes_strict_checkpoint_and_never_changes_teacher(self):
        before = copy.deepcopy(self.teacher.state_dict())
        cache = cache_optional_teacher(self.teacher, self.data, 2)
        val = synthetic_split(4, 72, 7300000)
        model = OptionalSRSStudent(4, 2, "group")
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "student"
            args = SimpleNamespace(learning_rate=.001, epochs=2, amp=False, seed=1, kd_weight=1.,
                batch_size=2, validate_every=1, patience=3, max_train_seconds=30, teacher_hash="test", hard_case_kd=10.)
            from estimation.distill_optional_srs import mode_errors
            reference = mode_errors(self.teacher, val.inputs.model_args(), val.target, 2)
            stats = train_candidate(model, self.data.inputs.model_args(), self.data.target, cache,
                val.inputs.model_args(), val.target, reference, args, prefix,
                hard_rows=torch.tensor([True, False, True, False]), val_cohorts={"first_half": np.arange(4) < 2})
            self.assertEqual(stats["epochs_completed"], 2)
            restored = load_optional_student(prefix.with_suffix(".pt"))
            with torch.inference_mode():
                torch.testing.assert_close(model.eval()(*val.inputs.model_args()), restored(*val.inputs.model_args()), atol=0, rtol=0)
            bad = torch.load(prefix.with_suffix(".pt"), weights_only=True)
            bad["contract_fingerprint"] = "wrong"
            torch.save(bad, prefix.with_suffix(".pt"))
            with self.assertRaises(ValueError):
                load_optional_student(prefix.with_suffix(".pt"))
        for key, value in before.items():
            torch.testing.assert_close(value, self.teacher.state_dict()[key], atol=0, rtol=0)

    def test_continued_weights_survive_when_every_training_epoch_is_worse(self):
        model = OptionalSRSStudent(4, 2, "flat")
        before = copy.deepcopy(model.state_dict())
        cache = cache_optional_teacher(self.teacher, self.data, 2)
        modes = ("with_srs", "no_srs", "mixed_srs")
        initial = {mode: np.ones(4) for mode in modes}
        worse = {mode: np.full(4, 2.) for mode in modes}
        args = SimpleNamespace(learning_rate=.001, epochs=1, amp=False, seed=1, kd_weight=1.,
            batch_size=2, validate_every=1, patience=3, max_train_seconds=30, teacher_hash="test")
        with tempfile.TemporaryDirectory() as tmp, patch(
                "estimation.distill_optional_srs.mode_errors", side_effect=[initial, worse]):
            stats = train_candidate(model, self.data.inputs.model_args(), self.data.target, cache,
                self.data.inputs.model_args(), self.data.target, initial, args, Path(tmp) / "student")
        self.assertEqual(stats["best_epoch"], 0)
        for key, value in before.items():
            torch.testing.assert_close(value, model.state_dict()[key], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
