"""Colab KD from best_optional_srs; validation search and sealed test evaluation.

Writes prefixed files inside an EXISTING output directory. Never writes Drive
or uploads datasets. NMSE degradation is relative linear error, not dB percent.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from data.legacy_history_adapter import load_waveform_split, split_seed_ids
from estimation.best_optional_srs import load_best_optional
from estimation.experiment_srs_history import (
    cpu_session, export_history, nmse, regression_distillation_loss, sha256,
    validate_seed_splits,
)
from estimation.optional_srs_student import OptionalSRSStudent, load_optional_student
from estimation.srs_history import CONTRACT_FINGERPRINT


def write_json(path, value):
    """Persist finite, reviewable evidence without silently allowing NaN metrics."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def output_path(prefix, suffix):
    return Path(str(prefix) + suffix)


@torch.inference_mode()
def cache_optional_teacher(teacher, data, batch_size):
    """Cache FP32 predictions in current V3 units for both SRS states, train only."""
    if data.provenance.get("split") != "train":
        raise ValueError("Teacher target cache is restricted to the training split.")
    teacher.eval().requires_grad_(False)
    device = next(teacher.parameters()).device
    cached = [[], []]
    for start in range(0, len(data.target), batch_size):
        d, s, f = (v[start:start + batch_size].to(device) for v in data.inputs.model_args())
        for index, available in enumerate((s, torch.zeros_like(s))):
            cached[index].append(teacher(d, available, f).float().detach())
    return tuple(torch.cat(v) for v in cached)


@torch.inference_mode()
def mode_errors(model, inputs, target, batch_size):
    """Per-row linear NMSE for present/missing/mixed availability on identical rows."""
    model.eval()
    result = {key: [] for key in ("with_srs", "no_srs", "mixed_srs")}
    for start in range(0, len(target), batch_size):
        d, s, f = (v[start:start + batch_size] for v in inputs)
        y = target[start:start + batch_size]
        available, absent = model(d, s, f), model(d, torch.zeros_like(s), f)
        drop = torch.arange(start, start + len(d), device=d.device) % 2 == 0
        for name, prediction in (("with_srs", available), ("no_srs", absent),
                ("mixed_srs", torch.where(drop[:, None, None, None, None], absent, available))):
            result[name].append(nmse(prediction.float(), y).cpu())
    return {key: torch.cat(value).numpy().astype(np.float64) for key, value in result.items()}


def relative_gate(student, reference, limit=.01, seeds=None, draws=4000):
    """Paired relative mean-NMSE gap with optional seed-cluster upper 95% bound.

    Uses ratio of means, NOT mean sample ratios or percent of negative dB.
    With seeds, pass requires both point estimate and bootstrap upper bound.
    """
    student, reference = np.asarray(student, np.float64), np.asarray(reference, np.float64)
    if (student.ndim != 1 or student.shape != reference.shape or not len(student)
            or not np.isfinite(student).all() or not np.isfinite(reference).all()
            or (student < 0).any() or (reference < 0).any() or reference.mean() <= 0
            or not np.isfinite(limit) or limit < 0):
        raise ValueError("Expected paired finite nonnegative errors and positive reference mean.")
    ratio = student.mean() / reference.mean()
    gap = ratio - 1
    result = {"relative_nmse_increase": float(gap), "limit": limit,
              "point_pass": bool(ratio <= 1 + limit)}
    if seeds is not None:
        seeds = np.asarray(seeds)
        if seeds.shape != student.shape or len(np.unique(seeds)) < 2 or draws < 100:
            raise ValueError("At least two aligned independent seed clusters required.")
        unique = np.unique(seeds)
        a = np.array([student[seeds == seed].sum() for seed in unique])
        b = np.array([reference[seeds == seed].sum() for seed in unique])
        index = np.random.default_rng(20261020).integers(len(unique), size=(draws, len(unique)))
        denominator = b[index].sum(1)
        if (denominator <= 0).any():
            raise ValueError("Zero reference energy in a bootstrap draw.")
        ratio_ci = np.quantile(a[index].sum(1) / denominator, [.025, .975])
        result.update(ci95_relative_increase=(ratio_ci - 1).tolist(), independent_seeds=len(unique),
                      confidence_pass=bool(ratio_ci[1] <= 1 + limit))
    result["passed"] = result["point_pass"] and result.get("confidence_pass", True)
    return result


def paired_benchmark(sessions, feeds, runs=400, warmup=40):
    """Alternate order on identical FP32 contiguous inputs; measure session.run.

    All sessions are CPU EP, sequential execution, one intra/inter-op thread,
    ORT_ENABLE_ALL. Packing and validation costs are excluded for every model.
    """
    if runs < 20 or warmup < 1:
        raise ValueError("Too few timing repetitions.")
    import onnxruntime as ort
    for name, session in sessions.items():
        options = session.get_session_options()
        if (session.get_providers() != ["CPUExecutionProvider"]
                or options.intra_op_num_threads != 1 or options.inter_op_num_threads != 1
                or options.execution_mode != ort.ExecutionMode.ORT_SEQUENTIAL
                or options.graph_optimization_level != ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
            raise ValueError("Benchmark requires identical CPU/one-thread/sequential/ALL session settings.")
        if any(v.dtype != np.float32 or not v.flags.c_contiguous for v in feeds[name].values()):
            raise ValueError("Benchmark feeds must be contiguous FP32 for every model.")
    names = list(sessions)
    for _ in range(warmup):
        for name in names:
            sessions[name].run(None, feeds[name])
    values = {name: [] for name in names}
    rng = np.random.default_rng(19)
    for _ in range(runs):
        for name in rng.permutation(names):
            start = time.perf_counter_ns()
            sessions[name].run(None, feeds[name])
            values[name].append((time.perf_counter_ns() - start) / 1000)
    return {name: {"p50_us": float(np.median(v)), "p95_us": float(np.percentile(v, 95)),
                   "runs": runs, "warmup": warmup} for name, v in values.items()}


def cohort_masks(groups):
    """Predeclared marginal cohorts; never treat continuous SNR/fd as singleton tests.

    Profiles, SNR bins and Doppler bins are separate cohorts. This avoids the
    almost-singleton Cartesian groups produced by continuous simulation metadata.
    Accuracy confidence still comes from paired independent trajectory seeds.
    """
    parsed = [re.fullmatch(r"profile(\d+)/fd([^/]+)/snr([^/]+)", group) for group in groups]
    if any(value is None for value in parsed):
        raise ValueError("Unrecognized audited waveform group metadata.")
    profile = np.array([int(value[1]) for value in parsed])
    fd = np.array([float(value[2]) for value in parsed])
    snr = np.array([float(value[3]) for value in parsed])
    if not np.isfinite(fd).all() or not np.isfinite(snr).all():
        raise ValueError("Non-finite waveform cohort metadata.")
    result = {f"profile/{p}": profile == p for p in np.unique(profile)}
    for label, values, edges in (("snr_db", snr, [-np.inf, 0, 5, 10, 15, 20, 25, np.inf]),
                                 ("doppler_hz", fd, [-np.inf, 30, 100, 200, np.inf])):
        for low, high in zip(edges[:-1], edges[1:]):
            mask = (values >= low) & (values < high)
            if mask.any():
                result[f"{label}/[{low},{high})"] = mask
    return result


def validation_ratios(errors, reference, cohorts=None):
    """Return full-mode and optional predeclared cohort ratios for minimax selection."""
    ratios = {key: float(errors[key].mean() / reference[key].mean()) for key in errors}
    for cohort, mask in (cohorts or {}).items():
        for mode in errors:
            ratios[f"{cohort}/{mode}"] = float(errors[mode][mask].mean() / reference[mode][mask].mean())
    return ratios


def weighted_distillation_loss(prediction, target, teacher_prediction, weights):
    """Truth NMSE plus per-row teacher penalties in shared truth-energy units.

    Weights are training metadata, never inference inputs. Both weights and
    teacher predictions are detached; hard rows cannot update the teacher.
    """
    if (prediction.shape != target.shape or teacher_prediction.shape != target.shape
            or weights.shape != (len(target),) or not torch.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError("Expected matching channels and finite nonnegative per-row KD weights.")
    truth = nmse(prediction, target).mean()
    axes = tuple(range(1, target.ndim))
    energy = target.square().sum(axes).clamp_min(1e-8)
    kd = (prediction - teacher_prediction.detach()).square().sum(axes) / energy
    return truth + (weights.detach() * kd).mean(), truth.detach(), kd.mean().detach()


def train_candidate(model, inputs, target, teacher_cache, val_inputs, val_target,
                    teacher_val, args, prefix, hard_rows=None, val_cohorts=None):
    """Train resident tensors with FP32 KD reductions and worst-mode selection.

    One cached teacher target matches each student's SRS dropout. No per-batch
    teacher forward, data decompression, feature construction, or target re-scaling.
    A low-rate truth refinement follows imitation under the same validation rule.
    """
    device = target.device
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * .03)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    initial_errors = mode_errors(model, val_inputs, val_target, args.batch_size)
    initial_score = max(validation_ratios(initial_errors, teacher_val, val_cohorts).values())
    best, best_epoch, stale = float(initial_score), 0, 0
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = []

    def save_best():
        torch.save({"model_variant": "optional_srs_student", "contract_fingerprint": CONTRACT_FINGERPRINT,
                    "architecture": {"channels": model.channels, "blocks": model.num_blocks,
                                     "normalization": model.normalization, "context_hidden": model.context_hidden},
                    "model": state, "teacher_sha256": args.teacher_hash,
                    "selection": "minimum worst full-mode/cohort truth validation ratio including initialization" if val_cohorts else
                                 "minimum worst full-mode truth validation ratio including initialization",
                    "best_epoch": best_epoch, "resume_supported": False}, output_path(prefix, ".pt"))

    save_best()
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(args.epochs):
        if getattr(args, "context_only", False):
            model.eval()  # Frozen convolutions require frozen BN buffers too.
            model.film_generator.train()
        else:
            model.train()
        loss_sum = torch.zeros((), device=device)
        count = 0
        # Higher imitation early, truth refinement later; fixed before any test.
        weight = args.kd_weight * (1. if epoch < args.epochs * .7 else .2)
        for ids in torch.randperm(len(target), device=device, generator=rng).split(args.batch_size):
            d, s, f = (v[ids] for v in inputs)
            drop = torch.rand(len(ids), device=device, generator=rng) < getattr(args, "srs_dropout", .5)
            masked_srs = s * (~drop)[:, None, None, None]
            teacher_target = torch.where(drop[:, None, None, None, None], teacher_cache[1][ids], teacher_cache[0][ids])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=args.amp):
                prediction = model(d, masked_srs, f)
            if hard_rows is None:
                loss, _, _ = regression_distillation_loss(prediction.float(), target[ids], teacher_target, weight)
            else:
                weights = torch.full((len(ids),), weight, device=device)
                hard_missing = hard_rows[ids] & drop
                weights[hard_missing] = max(weight, args.hard_case_kd)
                loss, _, _ = weighted_distillation_loss(prediction.float(), target[ids], teacher_target, weights)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite KD loss; refusing invalid checkpoint.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(ids)
            count += len(ids)
        scheduler.step()
        if (epoch + 1) % args.validate_every == 0 or epoch == args.epochs - 1:
            errors = mode_errors(model, val_inputs, val_target, args.batch_size)
            ratios = validation_ratios(errors, teacher_val, val_cohorts)
            score = max(ratios.values())
            row = {"epoch": epoch + 1, "loss": float(loss_sum / count), "kd_weight": weight,
                   "worst_val_ratio": score, "val_ratios": ratios, "seconds": time.perf_counter() - started}
            history.append(row)
            print(json.dumps({"candidate": str(prefix), **row}), flush=True)
            if score < best:
                best, best_epoch, stale = score, epoch + 1, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_best()
            else:
                stale += 1
            write_json(output_path(prefix, "_training.json"), history)
            if stale >= args.patience or time.perf_counter() - started >= args.max_train_seconds:
                break
    if state is None:
        raise ValueError("No validated checkpoint produced.")
    model.load_state_dict(state)
    model.eval()
    return {"initial_worst_val_ratio": float(initial_score), "best_worst_val_ratio": best, "best_epoch": best_epoch, "epochs_completed": epoch + 1,
            "training_seconds": time.perf_counter() - started, "precision": "amp" if args.amp else "fp32",
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0}


def search(args, paths, teacher):
    """Search exclusively using train/validation; freeze choice before test access."""
    wall = time.perf_counter()
    train, val = (load_waveform_split(paths[s], s) for s in ("train", "val"))
    validate_seed_splits(train.trajectory_ids, val.trajectory_ids, split_seed_ids(paths["test"], "test"))
    device = torch.device(args.device)
    train_inputs = tuple(v.to(device) for v in train.inputs.model_args())
    val_inputs = tuple(v.to(device) for v in val.inputs.model_args())
    train_target, val_target = train.target.to(device), val.target.to(device)
    teacher.to(device).eval().requires_grad_(False)
    cache_start = time.perf_counter()
    cached = cache_optional_teacher(teacher, train, args.batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize()
    cache_seconds = time.perf_counter() - cache_start
    teacher_val = mode_errors(teacher, val_inputs, val_target, args.batch_size)
    hard_rows = None
    if args.hard_case_kd:
        train_cohorts = cohort_masks(train.groups)
        hard_rows = torch.as_tensor(train_cohorts.get("snr_db/[-inf,0)", np.zeros(len(train.target), bool))
            | train_cohorts.get("doppler_hz/[200,inf)", np.zeros(len(train.target), bool)), device=device)
    val_cohorts = cohort_masks(val.groups) if args.cohort_validation else None
    candidates = []
    for text in args.architectures:
        channels, blocks, norm = text.split(":")
        torch.manual_seed(args.seed)
        model = OptionalSRSStudent(int(channels), int(blocks), norm)
        transfer = model.initialize_from_teacher(teacher.cpu())
        teacher.to(device)
        prefix = output_path(args.prefix, "_" + text.replace(":", "_"))
        if output_path(prefix, ".pt").exists():
            raise FileExistsError(f"Refusing to overwrite candidate {prefix}.")
        if args.initial_student:
            initial = load_optional_student(args.initial_student)
            if (initial.channels, initial.num_blocks, initial.normalization) != (model.channels, model.num_blocks, model.normalization):
                raise ValueError("Initial student width/depth/normalization differs from requested architecture.")
            model = initial
            transfer = {"continued_student_sha256": sha256(args.initial_student), "optimizer": "fresh"}
        elif args.prune_student:
            donor = load_optional_student(args.prune_student)
            transfer = model.initialize_from_flat_student(donor)
            transfer["donor_sha256"] = sha256(args.prune_student)
        if args.context_hidden:
            model.add_nonlinear_context(args.context_hidden)
            transfer["context_hidden"] = args.context_hidden
        if args.context_only:
            model.requires_grad_(False)
            model.film_generator.requires_grad_(True)
        stats = train_candidate(model.to(device), train_inputs, train_target, cached,
                                val_inputs, val_target, teacher_val, args, prefix, hard_rows, val_cohorts)
        errors = mode_errors(model, val_inputs, val_target, args.batch_size)
        gates = {key: relative_gate(errors[key], teacher_val[key]) for key in errors}
        model = model.fused_for_inference()
        example = tuple(v[:1].cpu() for v in val_inputs)
        export_history(model, example, output_path(prefix, ".onnx"))
        sessions = {"teacher": cpu_session(args.teacher_onnx), "student": cpu_session(output_path(prefix, ".onnx"))}
        feed = {name: v.contiguous().numpy() for name, v in zip(("dmrs", "srs", "doppler"), example)}
        timing = paired_benchmark(sessions, {key: feed for key in sessions}, args.timing_runs)
        speed = timing["teacher"]["p50_us"] / timing["student"]["p50_us"]
        candidate = {"prefix": str(prefix), "architecture": text, "transfer": transfer, "training": stats,
                     "validation": gates, "timing": timing, "speedup_p50": speed,
                     "parameters": sum(v.numel() for v in model.parameters()),
                     "validation_eligible": all(v["passed"] for v in gates.values()) and speed >= args.min_speedup
                                            and stats["best_worst_val_ratio"] <= 1.01,
                     "onnx_sha256": sha256(output_path(prefix, ".onnx"))}
        candidates.append(candidate)
        write_json(output_path(args.prefix, "_search.json"), {"candidates": candidates, "test_used": False})
        print(json.dumps({"CANDIDATE_COMPLETE": candidate}), flush=True)
    eligible = [v for v in candidates if v["validation_eligible"]]
    selected = min(eligible, key=lambda v: v["timing"]["student"]["p50_us"]) if eligible else min(
        candidates, key=lambda v: v["training"]["best_worst_val_ratio"])
    report = {"candidates": candidates, "selected": selected["prefix"],
              "selection_passed": bool(eligible), "test_used": False,
              "teacher_sha256": args.teacher_hash, "teacher_onnx_sha256": sha256(args.teacher_onnx),
              "cache_seconds": cache_seconds, "cache_bytes": sum(v.numel() * v.element_size() for v in cached),
              "teacher_validation_nmse": {k: float(v.mean()) for k, v in teacher_val.items()},
              "data_sha256": {str(p): sha256(p) for ps in paths.values() for p in ps},
              "wall_seconds": time.perf_counter() - wall,
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "source_sha256": {str(p): sha256(p) for p in sorted(Path("src").rglob("*.py"))},
              "environment": {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}}
    write_json(output_path(args.prefix, "_search.json"), report)
    print(json.dumps({"SEARCH_COMPLETE": report}), flush=True)


def evaluate(args, paths, teacher):
    """Score a preselected ONNX export and require paired 95% confidence gates."""
    selection = json.loads(output_path(args.prefix, "_search.json").read_text())
    if selection["teacher_sha256"] != args.teacher_hash:
        raise ValueError("Teacher changed after selection.")
    if selection["teacher_onnx_sha256"] != sha256(args.teacher_onnx):
        raise ValueError("Teacher ONNX changed after selection.")
    selected = next(v for v in selection["candidates"] if v["prefix"] == selection["selected"])
    prefix = args.selected_prefix or Path(selection["selected"])
    if sha256(output_path(prefix, ".onnx")) != selected["onnx_sha256"]:
        raise ValueError("Selected export changed after validation.")
    recorded_hashes = {Path(p).name: value for p, value in selection["data_sha256"].items()}
    if len(recorded_hashes) != len(selection["data_sha256"]):
        raise ValueError("Ambiguous duplicate shard names in selection manifest.")
    for ps in paths.values():
        for path in ps:
            if sha256(path) != recorded_hashes.get(path.name):
                raise ValueError("Data changed after selection.")
    data = load_waveform_split(paths["test"], "test")
    inputs = data.inputs.model_args()
    sessions = {"teacher": cpu_session(args.teacher_onnx), "student": cpu_session(output_path(prefix, ".onnx"))}
    student = load_optional_student(output_path(prefix, ".pt")).fused_for_inference()
    errors = {key: {mode: [] for mode in ("with_srs", "no_srs", "mixed_srs")} for key in sessions}
    max_drift = {key: 0. for key in sessions}
    for start in range(0, len(data.target), args.batch_size):
        d, s, f = (v[start:start + args.batch_size] for v in inputs)
        drop = torch.arange(start, start + len(d)) % 2 == 0
        mixed = s.clone(); mixed[drop] = 0
        predictions = {key: {} for key in sessions}
        for mode, available in (("with_srs", s), ("no_srs", torch.zeros_like(s)), ("mixed_srs", mixed)):
            feed = {k: v.contiguous().numpy() for k, v in zip(("dmrs", "srs", "doppler"), (d, available, f))}
            for name, session in sessions.items():
                prediction = torch.from_numpy(session.run(None, feed)[0])
                with torch.inference_mode():
                    expected = (student if name == "student" else teacher)(d, available, f)
                drift = float((prediction - expected).abs().max())
                max_drift[name] = max(max_drift[name], drift)
                if not torch.isfinite(prediction).all() or drift > 1e-5:
                    raise ValueError(f"ONNX parity/finiteness failed for {name}: {drift}")
                predictions[name][mode] = prediction
                errors[name][mode].extend(nmse(prediction, data.target[start:start + len(d)]).tolist())
        for name in sessions:
            expected = torch.where(drop[:, None, None, None, None], predictions[name]["no_srs"], predictions[name]["with_srs"])
            torch.testing.assert_close(predictions[name]["mixed_srs"], expected, atol=1e-5, rtol=1e-5)
    gates = {mode: relative_gate(errors["student"][mode], errors["teacher"][mode], seeds=data.trajectory_ids)
             for mode in errors["student"]}
    group_gates = {}
    groups = np.asarray(data.groups)
    for group, mask in cohort_masks(data.groups).items():
        group_gates[group] = {mode: relative_gate(np.asarray(errors["student"][mode])[mask],
            np.asarray(errors["teacher"][mode])[mask]) for mode in errors["student"]}
        group_gates[group]["samples"] = int(mask.sum())
        group_gates[group]["independent_seeds"] = len(set(np.asarray(data.trajectory_ids)[mask].tolist()))
    example = tuple(v[:1].contiguous().numpy() for v in inputs)
    timing = {}
    for mode in ("with_srs", "no_srs"):
        feed = dict(zip(("dmrs", "srs", "doppler"), example))
        if mode == "no_srs":
            feed["srs"] = np.zeros_like(feed["srs"])
        timing[mode] = paired_benchmark(sessions, {name: feed for name in sessions}, args.timing_runs)
    speed_pass = all(t["teacher"]["p50_us"] / t["student"]["p50_us"] >= args.min_speedup
                     and t["teacher"]["p95_us"] / t["student"]["p95_us"] >= args.min_speedup for t in timing.values())
    result = {"status": "PASS" if all(v["passed"] for v in gates.values()) and speed_pass else "FAIL",
              "selected": str(prefix), "accuracy_gates": gates, "by_group": group_gates,
              "cohort_policy": "predeclared profile/SNR/Doppler marginal bins, exploratory stress results; primary gates are full paired modes with seed CI",
              "metrics": {name: {mode: {"mean_nmse": float(np.mean(v)), "nmse_db": float(10 * np.log10(np.mean(v)))}
                                    for mode, v in modes.items()} for name, modes in errors.items()},
              "timing": timing, "speed_pass": speed_pass, "minimum_speedup": args.min_speedup,
              "onnx_max_abs_drift": max_drift, "teacher_sha256": args.teacher_hash,
              "student_onnx_sha256": sha256(output_path(prefix, ".onnx")),
              "environment": {"platform": platform.platform(), "processor": platform.processor(), "onnxruntime": __import__('onnxruntime').__version__,
                              "provider": "CPUExecutionProvider", "intra_threads": 1, "inter_threads": 1, "dtype": "float32",
                              "shape": {k: list(v.shape) for k, v in zip(("dmrs", "srs", "doppler"), example)}},
              "limitations": ["Previously examined waveform test; not blind", "25 PRB accuracy only", "No BLER or OTA evidence",
                              "One training seed; bootstrap covers data sampling, not retraining variance",
                              "Simulated missing SRS and oracle noise/Doppler", "session.run timing excludes packing"]}
    np.savez_compressed(output_path(args.prefix, "_test_errors.npz"), trajectory_id=np.asarray(data.trajectory_ids), group=groups,
                        **{f"{name}/{mode}": np.asarray(v) for name, modes in errors.items() for mode, v in modes.items()})
    write_json(output_path(args.prefix, "_test.json"), result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("search", "evaluate"))
    parser.add_argument("--teacher", type=Path, default=Path("artifacts/models/best_optional_srs.pt"))
    parser.add_argument("--teacher-onnx", type=Path, default=Path("artifacts/models/best_optional_srs.onnx"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True, help="File prefix in an existing directory.")
    parser.add_argument("--architectures", nargs="+", default=["16:4:group", "24:3:batch", "24:3:group", "24:4:flat"])
    warm_start = parser.add_mutually_exclusive_group()
    warm_start.add_argument("--initial-student", type=Path)
    warm_start.add_argument("--prune-student", type=Path, help="Structured width pruning of a trained flat student before KD.")
    parser.add_argument("--selected-prefix", type=Path, help="Relocated copy of the sealed student; ONNX hash must match selection.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--amp", action="store_true")
    for name, default in (("epochs", 200), ("batch-size", 64), ("validate-every", 5), ("patience", 12),
                          ("seed", 20261020), ("timing-runs", 400)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--kd-weight", type=float, default=1.)
    parser.add_argument("--srs-dropout", type=float, default=.5)
    parser.add_argument("--hard-case-kd", type=float, default=0., help="Minimum KD weight for missing-SRS train rows at SNR<0 dB or fd>=200 Hz.")
    parser.add_argument("--cohort-validation", action="store_true", help="Minimize worst validation ratio across modes and all predeclared marginal cohorts.")
    parser.add_argument("--context-hidden", type=int, default=0, help="Replace linear FiLM with an initially equivalent nonnegative-context MLP (0 disables; otherwise >=4).")
    parser.add_argument("--context-only", action="store_true", help="Train only FiLM conditioning; freeze all core weights and BN statistics.")
    parser.add_argument("--max-train-seconds", type=float, default=600.)
    parser.add_argument("--min-speedup", type=float, default=2.)
    args = parser.parse_args()
    for name in ("epochs", "batch_size", "validate_every", "patience", "timing_runs", "learning_rate", "kd_weight", "max_train_seconds", "min_speedup"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be finite and positive.")
    if not args.prefix.parent.is_dir() or "drive" in [p.lower() for p in args.prefix.resolve().parts]:
        parser.error("Output must be in an existing local directory, outside mounted Drive.")
    if args.action == "search" and output_path(args.prefix, "_search.json").exists():
        parser.error("Search prefix already exists; preserve evidence with another filename prefix.")
    if args.amp and args.device != "cuda":
        parser.error("AMP requires CUDA.")
    if not np.isfinite(args.srs_dropout) or not 0 <= args.srs_dropout <= 1:
        parser.error("SRS dropout must lie in [0,1].")
    if not np.isfinite(args.hard_case_kd) or args.hard_case_kd < 0:
        parser.error("Hard-case KD must be finite and nonnegative.")
    if args.context_hidden != 0 and args.context_hidden < 4:
        parser.error("Context hidden width must be zero or at least four.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; refusing CPU fallback.")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.teacher_hash = sha256(args.teacher)
    teacher = load_best_optional(args.teacher)
    paths = {split: sorted(args.data_dir.glob(f"{split}_*.h5")) for split in ("train", "val", "test")}
    if any(not value for value in paths.values()):
        parser.error("Missing audited waveform shards.")
    (search if args.action == "search" else evaluate)(args, paths, teacher)


if __name__ == "__main__":
    main()
