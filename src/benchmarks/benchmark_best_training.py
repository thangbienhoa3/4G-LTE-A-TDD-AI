"""Measure resident-batch AMP versus FP32 optimizer steps on one CUDA GPU."""
import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from data.srs_history_data import synthetic_split
from estimation.best_optional_srs import BestOptionalSRS
from estimation.channel_ops import build_model_from_checkpoint
from estimation.experiment_srs_history import nmse
from estimation.optional_srs_student import load_optional_student


def main():
    """Write measured steps/s; this excludes data loading and validation scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--student-checkpoint", type=Path, help="Benchmark a distilled optional-SRS student instead of best.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise ValueError("CUDA GPU required; no CPU fallback.")
    torch.set_num_threads(2)
    torch.manual_seed(20261019)
    if args.student_checkpoint:
        initial = load_optional_student(args.student_checkpoint)
    else:
        best, _ = build_model_from_checkpoint(torch.load("artifacts/models/best.pt", map_location="cpu", weights_only=True))
        initial = BestOptionalSRS(best)
    data = synthetic_split(64, 300, 8000000)
    d, s, f = (v.cuda() for v in data.inputs.model_args())
    s.zero_()
    target = data.target.cuda()
    records = []
    for round_index in range(4):
        for amp in ((False, True) if round_index % 2 == 0 else (True, False)):
            model = copy.deepcopy(initial).cuda().train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=amp)

            def step():
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    prediction = model(d, s, f)
                loss = nmse(prediction.float(), target).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                return loss

            for _ in range(5):
                step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(20):
                loss = step()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            records.append({"round": round_index, "amp": amp, "seconds": seconds,
                            "steps_per_second": 20 / seconds,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "finite_loss": bool(torch.isfinite(loss))})
            del model, optimizer, scaler
    medians = {name: statistics.median(r['steps_per_second'] for r in records if r['amp'] == enabled)
               for name, enabled in (("fp32", False), ("amp", True))}
    report = {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "model": str(args.student_checkpoint) if args.student_checkpoint else "best_optional_srs",
              "batch": 64, "K": 300, "steps_per_round": 20, "warmup_steps": 5,
              "median_steps_per_second": medians, "amp_speed_ratio": medians['amp'] / medians['fp32'],
              "records": records, "scope": "resident synthetic DMRS-only batch; optimizer+clipping+input validation; excludes loading/evaluation/export; no accuracy comparison"}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
