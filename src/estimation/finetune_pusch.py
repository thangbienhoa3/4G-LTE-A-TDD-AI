"""Fine-tune existing teacher/student on coded PUSCH; evaluate and export ONNX.

The HDF5 truth and waveform-derived features are never corrupted. Metadata
errors are sampled online, independently of the channel/noise/payload RNG.
"""
from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import copy
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from data.channel_data import SISOChannelDataset, load_splits, resolve_dataset_paths
from estimation.channel_contract import NORMALIZED_FEATURE_SPEC
from estimation.channel_model import sample_nmse
from estimation.channel_ops import build_model_from_checkpoint, save_checkpoint
from estimation.subband import FullBandBatchSampler

RB_VALUES = (6, 15, 25, 50, 75, 100)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def corrupt_metadata(inputs, probability=0.5, *, generator=None, case=None):
    """Only change channels 4/5 of the canonical seven-feature contract.

    Selected examples choose SNR-only, stale-Doppler-only, or both uniformly.
    Stale Doppler is an alternative historical hypothesis, not a measured
    past Doppler label. SNR errors are clipped to the model's training bounds.
    """
    if inputs.shape[1] != 7 or not 0 <= probability <= 1:
        raise ValueError("Expected canonical seven features and probability [0,1].")
    if case is None and probability == 0:
        return inputs
    result = inputs.clone()
    n, device = len(inputs), inputs.device
    if case is not None:
        if case.startswith("snr"):
            result[:, 4] = (result[:, 4] + float(case[3:]) / 35).clamp(0, 1)
        elif case == "doppler_stale70":
            result[:, 5] = 70 / 300
        elif case != "clean":
            raise ValueError(f"Unknown metadata case {case}")
        return result
    selected = torch.rand(n, device=device, generator=generator) < probability
    kind = torch.randint(3, (n,), device=device, generator=generator)
    errors = torch.tensor([-6., -3., 3., 6.], device=device)
    bias = errors[torch.randint(4, (n,), device=device, generator=generator)]
    snr_mask = selected & (kind != 1)
    result[snr_mask, 4] = (result[snr_mask, 4] + bias[snr_mask, None, None] / 35).clamp(0, 1)
    # Uniformly choose one of the five other hypotheses; never reuse truth.
    grid = torch.tensor([0., 5., 30., 70., 100., 300.], device=device)
    true_index = (inputs[:, 5, 0, 0, None] * 300 - grid).abs().argmin(1)
    old_index = torch.randint(5, (n,), device=device, generator=generator)
    old_index += (old_index >= true_index).long()
    fd_mask = selected & (kind != 0)
    result[fd_mask, 5] = (grid[old_index[fd_mask]] / 300)[:, None, None]
    return result


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model, spec = build_model_from_checkpoint(checkpoint, device)
    if spec.fingerprint != NORMALIZED_FEATURE_SPEC.fingerprint:
        raise ValueError("This experiment requires the canonical lte_h5_v2 feature spec.")
    return model, checkpoint, spec


def loader(dataset, batch, device, *, shuffle=False, seed=2026):
    sampler = FullBandBatchSampler(dataset, batch, shuffle=shuffle,
                                  generator=torch.Generator().manual_seed(seed))
    return DataLoader(dataset, batch_sampler=sampler, num_workers=0,
                      pin_memory=device.type == "cuda")


def check_payload(dataset):
    if any(not getattr(child, "pusch_payload", False) for child in dataset.datasets):
        raise ValueError("All shards must declare waveform_kind='pusch_payload'.")


@torch.inference_mode()
def scores(model, batches, device, probability=0., case=None):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(1729)
    totals, count = [0., 0.], 0
    for inputs, target in batches:
        inputs, target = inputs.to(device), target.to(device)
        altered = corrupt_metadata(inputs, probability, generator=generator, case=case)
        totals[0] += sample_nmse(model(altered), target).sum().item()
        totals[1] += sample_nmse(model.baseline(inputs), target).sum().item()
        count += len(inputs)
    if not count:
        raise ValueError("Empty dataset.")
    return tuple(value / count for value in totals)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    model, initial, spec = load_model(args.initialize_from, device)
    train_data, val_data, _ = load_splits(args.train, args.val, spec)
    check_payload(train_data)
    check_payload(val_data)
    train_batches = loader(train_data, args.batch_size, device, shuffle=True, seed=args.seed)
    val_batches = loader(val_data, args.batch_size, device)
    teacher = None
    if args.teacher:
        teacher, _, _ = load_model(args.teacher, device)
        teacher.eval().requires_grad_(False)
    elif args.distill_weight:
        raise ValueError("Nonzero distill-weight requires --teacher.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError("Use an empty output directory to preserve previous runs.")
    config = copy.deepcopy(initial["config"])
    config.update({key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()})
    config.update(chunk_size=0, chunk_overlap=0, dataset_id=None,
                  initialize_sha256=sha256(args.initialize_from),
                  teacher_sha256=sha256(args.teacher) if args.teacher else None,
                  metadata_policy="selected: SNR-only/Doppler-only/both equally; +/-3/6 dB; alternative stale Doppler",
                  train=[str(child.path) for child in train_data.datasets],
                  val=[str(child.path) for child in val_data.datasets])
    # Fingerprint actual data bytes, including generator source provenance.
    config["data_sha256"] = {str(child.path): sha256(child.path)
                             for data in (train_data, val_data) for child in data.datasets}
    config["dataset_id"] = hashlib.sha256(json.dumps(sorted(config["data_sha256"].values())).encode()).hexdigest()
    config["train_val_seed_ids"] = sorted(set().union(*(child.seeds for data in (train_data, val_data) for child in data.datasets)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=.5)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, _ = scores(model, val_batches, device, args.metadata_error_probability)
    clean, _ = scores(model, val_batches, device)
    if not math.isfinite(best) or not math.isfinite(clean):
        raise FloatingPointError("Nonfinite initial validation NMSE.")
    # Include the starting weights as a candidate: never discard a better start.
    def checkpoint(epoch):
        return dict(model=model.state_dict(), config=config, epoch=epoch,
                    best_nmse=best, feature_spec=spec.to_dict(),
                    feature_spec_fingerprint=spec.fingerprint,
                    input_contract=spec.contract)
    save_checkpoint(args.output_dir / "best.pt", checkpoint(-1))
    stale = 0
    with (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as log:
        log.write(json.dumps(dict(epoch=0, val_mixed_nmse=best, val_clean_nmse=clean)) + "\n")
        for epoch in range(args.epochs):
            model.train()
            total, count = 0., 0
            for inputs, target in train_batches:
                inputs, target = inputs.to(device), target.to(device)
                altered = corrupt_metadata(inputs, args.metadata_error_probability)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    prediction = model(altered)
                    loss = sample_nmse(prediction, target).mean()
                    if teacher is not None and args.distill_weight:
                        with torch.no_grad():
                            reference = teacher(altered)
                        loss = (1-args.distill_weight)*loss + args.distill_weight*sample_nmse(prediction, reference).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                total += loss.item() * len(inputs)
                count += len(inputs)
            mixed, ls = scores(model, val_batches, device, args.metadata_error_probability)
            clean, _ = scores(model, val_batches, device)
            if not math.isfinite(mixed):
                raise FloatingPointError("Nonfinite validation loss.")
            scheduler.step(mixed)
            improved = mixed < best
            stale = 0 if improved else stale + 1
            best = min(best, mixed)
            metrics = dict(epoch=epoch+1, train_loss=total/count,
                           val_mixed_nmse=mixed, val_clean_nmse=clean,
                           ls_nmse=ls, lr=optimizer.param_groups[0]["lr"])
            print(json.dumps(metrics), flush=True)
            log.write(json.dumps(metrics) + "\n")
            log.flush()
            save_checkpoint(args.output_dir / "latest.pt", checkpoint(epoch))
            if improved:
                save_checkpoint(args.output_dir / "best.pt", checkpoint(epoch))
            if stale >= args.patience:
                break


def evaluate(args):
    device = torch.device(args.device)
    rows = []
    for path in args.checkpoint:
        model, checkpoint, spec = load_model(path, device)
        children = [SISOChannelDataset(p, spec) for p in resolve_dataset_paths(args.test)]
        if any(child.split != "test" for child in children):
            raise ValueError("Evaluation requires test shards.")
        data = ConcatDataset(children)
        check_payload(data)
        training_seeds = set(checkpoint["config"].get("train_val_seed_ids", []))
        for split in ("train", "val"):
            for source in checkpoint["config"].get(split, []):
                if Path(source).is_file():
                    training_seeds.update(SISOChannelDataset(Path(source), spec).seeds)
        if training_seeds & set().union(*(child.seeds for child in children)):
            raise ValueError("Test trajectories overlap training/validation.")
        for rb in sorted({child.num_subcarriers//12 for child in children}):
            subset = ConcatDataset([child for child in children if child.num_subcarriers == rb*12])
            batches = loader(subset, args.batch_size, device)
            for case in ("clean", "snr-6", "snr-3", "snr+3", "snr+6", "doppler_stale70"):
                nmse, ls = scores(model, batches, device, case=case)
                rows.append(dict(checkpoint=str(path), checkpoint_sha256=sha256(path),
                                 rb=rb, case=case, samples=len(subset),
                                 nmse=nmse, nmse_db=10*math.log10(max(nmse, 1e-12)),
                                 ls_nmse_db=10*math.log10(max(ls, 1e-12))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} per-RB/metadata rows to {args.output}")


def export(args):
    import onnxruntime as ort
    model, checkpoint, spec = load_model(args.checkpoint, "cpu")
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("ONNX destination already exists.")
    data = [SISOChannelDataset(p, spec) for p in resolve_dataset_paths(args.test)]
    if any(child.split != "test" for child in data):
        raise ValueError("Parity inputs must come from test shards.")
    example = data[0][0][0][None]
    torch.onnx.export(model, example, str(args.output), opset_version=17,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch", 2: "subcarriers"},
                                    "output": {0: "batch", 2: "subcarriers"}}, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.output), sess_options=options, providers=["CPUExecutionProvider"])
    parity = []
    latency = []
    for rb in RB_VALUES:
        child = next((child for child in data if child.num_subcarriers == rb*12), None)
        if child is None:
            raise ValueError(f"Missing real {rb}-RB parity data.")
        values = torch.stack([child[i][0] for i in range(min(3, len(child)))])
        for case in ("clean", "snr+6", "doppler_stale70"):
            inputs = corrupt_metadata(values, case=case)
            with torch.inference_mode():
                expected = model(inputs).numpy()
            actual = session.run(None, {session.get_inputs()[0].name: inputs.numpy()})[0]
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
            parity.append(dict(rb=rb, case=case, max_abs_error=float(np.max(np.abs(actual-expected)))))
        single = values[:1].numpy()
        feed = {session.get_inputs()[0].name: single}
        for _ in range(20):
            session.run(None, feed)
        timings = []
        for _ in range(100):
            start = time.perf_counter()
            session.run(None, feed)
            timings.append((time.perf_counter()-start)*1000)
        latency.append(dict(rb=rb, batch=1, runs=100, mean_ms=float(np.mean(timings)),
                            p50_ms=float(np.percentile(timings, 50)), p99_ms=float(np.percentile(timings, 99))))
    contract = json.loads(Path(args.contract_template).read_text(encoding="utf-8"))
    contract.update(model_sha256=sha256(args.output), checkpoint_sha256=sha256(args.checkpoint),
                    training_seed_provenance="generator trajectory split; recorded data SHA256",
                    training_distribution="coded UL-SCH/QPSK PUSCH, 100-RB cell, allocated RB 6/15/25/50/75/100; online metadata errors",
                    finetune_config=checkpoint["config"], onnx_parity=parity,
                    onnx_cpu_latency=latency,
                    latency_scope="ORT CPU, session intra/inter threads=1, warmed, batch1; inference including Python call, excluding receiver stages")
    args.output.with_suffix(".contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(f"ONNX parity passed: {len(parity)} cases; {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--initialize-from", type=Path, required=True)
    training.add_argument("--train", nargs="+", required=True)
    training.add_argument("--val", nargs="+", required=True)
    training.add_argument("--teacher", type=Path)
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--patience", type=int, default=5)
    training.add_argument("--learning-rate", type=float, default=1e-4)
    training.add_argument("--metadata-error-probability", type=float, default=.5)
    training.add_argument("--distill-weight", type=float, default=0.)
    training.add_argument("--seed", type=int, default=2026)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    evaluation.add_argument("--test", nargs="+", required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    exporting = commands.add_parser("export")
    exporting.add_argument("--checkpoint", type=Path, required=True)
    exporting.add_argument("--test", nargs="+", required=True)
    exporting.add_argument("--output", type=Path, required=True)
    exporting.add_argument("--contract-template", type=Path, default=Path("configs/pusch_student_contract.json"))
    for command in (training, evaluation):
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
        command.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.command == "train" and (not 0 <= args.metadata_error_probability <= 1 or not 0 <= args.distill_weight <= 1
                                    or args.epochs < 1 or args.patience < 1 or args.learning_rate <= 0):
        parser.error("Invalid probability, epoch/patience or learning rate.")
    if getattr(args, "batch_size", 1) < 1:
        parser.error("Batch size must be positive.")
    torch.set_num_threads(2)
    {"train": train, "evaluate": evaluate, "export": export}[args.command](args)


if __name__ == "__main__":
    main()
