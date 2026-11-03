"""Verify report loss equations against the existing trainers on CPU.

Run from any directory with the project's PyTorch environment. No training
checkpoints or data are modified; results are written to report evidence.
"""
import json
from pathlib import Path
import sys

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from estimation.experiment_srs_history import nmse, regression_distillation_loss


def verify():
    """Check reductions, floors, analytic gradients and frozen KD targets."""
    torch.manual_seed(20261103)
    checks = []
    for rx in (1, 2):
        for scale in (1.0, 1e-6, 0.0):
            target = torch.randn(2, rx, 2, 3, 14) * scale
            prediction = (torch.randn_like(target) * .1).requires_grad_()
            teacher = torch.randn_like(target).requires_grad_()
            batch, branches = target.shape[:2]
            elements = target[0, 0].numel()
            energy = target.square().sum((2, 3, 4))
            truth_den = energy.clamp_min(elements * 1e-8)
            kd_den = energy.sum(1).clamp_min(1e-8)
            truth = ((prediction - target).square().sum((2, 3, 4)) / truth_den).mean()
            kd = ((prediction - teacher.detach()).square().sum((1, 2, 3, 4)) / kd_den).mean()
            weight = .3
            loss, actual_truth, actual_kd = regression_distillation_loss(
                prediction, target, teacher, weight)
            torch.testing.assert_close(nmse(prediction, target).mean(), truth)
            torch.testing.assert_close(actual_truth, truth.detach())
            torch.testing.assert_close(actual_kd, kd.detach())
            torch.testing.assert_close(loss, truth + weight * kd)
            loss.backward()
            expected = 2 * (prediction.detach() - target) / (
                batch * branches * truth_den[:, :, None, None, None])
            expected += 2 * weight * (prediction.detach() - teacher.detach()) / (
                batch * kd_den[:, None, None, None, None])
            torch.testing.assert_close(prediction.grad, expected, rtol=2e-5, atol=2e-6)
            assert teacher.grad is None
            # Central differences independently check one output's derivative.
            if scale == 1.0:
                # The loss is quadratic: a wider symmetric step avoids FP32
                # cancellation without introducing truncation error.
                step = .05
                plus, minus = prediction.detach().clone(), prediction.detach().clone()
                plus[0, 0, 0, 0, 0] += step
                minus[0, 0, 0, 0, 0] -= step
                fp = regression_distillation_loss(plus, target, teacher, weight)[0]
                fm = regression_distillation_loss(minus, target, teacher, weight)[0]
                torch.testing.assert_close((fp-fm)/(2*step), expected[0, 0, 0, 0, 0],
                                           rtol=.03, atol=2e-5)
            checks.append({'rx': rx, 'target_scale': scale, 'passed': True})

    x = torch.tensor(2.)
    w = torch.tensor(1., requires_grad=True)
    loss = (w*x-3).square()
    loss.backward()
    assert loss.item() == 1 and w.grad.item() == -4
    schedules = {}
    for name in ('distill_flat_32_4_flat_training.json',
                 'distill_refine32_32_4_flat_training.json'):
        rows = json.loads((REPO / 'artifacts/results/best_optional' / name).read_text())
        weights = {row['epoch']: row['kd_weight'] for row in rows}
        expected_weights = (1., .2) if 'refine' not in name else (.3, .06)
        assert all(weight == expected_weights[int(epoch > 210)]
                   for epoch, weight in weights.items())
        schedules[name] = {'epoch_210': weights[210], 'epoch_215': weights[215]}
    result = {'date': '2026-11-03', 'torch': str(torch.__version__),
              'loss_and_gradient_checks': checks, 'teacher_gradient': 'none',
              'scalar_example': {'loss': 1, 'weight_gradient': -4},
              'recorded_kd_schedules': schedules,
              'scope': 'Equation and gradient verification only; no retraining or accuracy claim.'}
    output = Path(__file__).resolve().parents[1] / 'evidence/training_loss_verification.json'
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('PASS: 6 loss/gradient/floor cases, finite differences, frozen teacher, scalar example, recorded KD schedules.')


if __name__ == '__main__':
    verify()
