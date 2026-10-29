"""Inspect real optimized graphs and short warm profiles; never rebuild ORT."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch

import try_depthwise_avx2 as bench
from data.legacy_history_adapter import load_waveform_split

ROOT = bench.ROOT
DEST = ROOT / "artifacts/results/pointwise_avx2/ort_analysis"


def main():
    """Locate exact layout boundaries around replaced layers, with ten profiled warm calls."""
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = load_waveform_split([ROOT / "artifacts/data/pusch_payload_rb025/test_rb025_part0001.h5"], "test", limit=1)
    feed = dict(zip(("dmrs", "srs", "doppler"), (np.ascontiguousarray(t.numpy()) for t in data.inputs.model_args())))
    source = onnx.load(ROOT / "artifacts/models/best_optional_srs.onnx")
    original_weights = {t.name: numpy_helper.to_array(t) for t in source.graph.initializer}
    selected = ("/blocks.0/layers/layers.5/Conv", "/blocks.2/layers/layers.5/Conv")
    source_nodes = {n.name: n for n in source.graph.node}
    report = {"ort_version": ort.__version__, "ort_build": ort.get_build_info(),
              "threads": 1, "scope": "Graph inspection + median per-node duration over 10 warm profiled calls",
              "limitations": "Profiling includes instrumentation overhead; not a replacement for unprofiled end-to-end measurements. Assembly dispatch cannot be inferred from graph names alone.",
              "variants": {}}
    for name, path in (("previous", ROOT / "artifacts/results/depthwise_avx2/candidate_depthwise.onnx"),
                       ("pointwise", ROOT / "artifacts/results/pointwise_avx2/candidate_pointwise.onnx")):
        opts = bench.options(True)
        if name == "pointwise":
            opts.register_custom_ops_library(str(ROOT / "artifacts/results/pointwise_avx2/pointwise.dll"))
        opts.optimized_model_filepath = str(DEST / (name + "_optimized.onnx"))
        opts.enable_profiling = True
        opts.profile_file_prefix = str(DEST / (name + "_warm"))
        opts.log_severity_level = 3
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        for _ in range(15):
            session.run(None, feed)
        events = json.loads(Path(session.end_profiling()).read_text())
        del session
        grouped = defaultdict(list)
        for e in events:
            if e.get("cat") == "Node":
                grouped[e["name"]].append(e)
        optimized = onnx.load(opts.optimized_model_filepath)
        producers = {o: n for n in optimized.graph.node for o in n.output}
        consumers = defaultdict(list)
        for node in optimized.graph.node:
            for i in node.input:
                consumers[i].append(node)
        optimized_weights = {t.name: numpy_helper.to_array(t) for t in optimized.graph.initializer}

        def details(node):
            observations = grouped[node.name + "_kernel_time"][-10:]
            assert len(observations) == 10
            args = observations[-1]["args"]
            return {"name": node.name, "op": node.op_type, "domain": node.domain,
                    "inputs": list(node.input), "outputs": list(node.output),
                    "median_profile_us": float(np.median([e["dur"] for e in observations])),
                    "input_shapes": args.get("input_type_shape"),
                    "output_shapes": args.get("output_type_shape"),
                    "activation_bytes": int(args.get("activation_size", 0)),
                    "output_bytes": int(args.get("output_size", 0))}

        variant = {"node_count": len(optimized.graph.node), "blocks": {}}
        reorders = [n for n in optimized.graph.node if n.op_type in ("ReorderInput", "ReorderOutput")]
        variant["reorder_count"] = len(reorders)
        variant["reorder_output_payload_bytes"] = sum(details(n)["output_bytes"] for n in reorders)
        variant["reorder_read_write_bytes_estimate"] = sum(details(n)["activation_bytes"] + details(n)["output_bytes"] for n in reorders)
        variant["reorder_median_duration_sum_us"] = sum(details(n)["median_profile_us"] for n in reorders)
        for original_name in selected:
            if name == "previous":
                conv = next(n for n in optimized.graph.node if n.domain == "com.microsoft.nchwc" and original_name in n.name)
                reorder = next(n for n in consumers[conv.output[0]] if n.op_type == "ReorderOutput")
                chain = [conv, reorder]
                weight = optimized_weights[conv.input[1]]
                original_weight = original_weights[source_nodes[original_name].input[1]]
                packing = {"same_shape": weight.shape == original_weight.shape,
                           "same_element_order": bool(np.array_equal(weight, original_weight)),
                           "same_values_after_sort": bool(np.array_equal(np.sort(weight.ravel()), np.sort(original_weight.ravel()))),
                           "optimized_weight_shape": list(weight.shape),
                           "optimized_weight_sha256": hashlib.sha256(weight.tobytes()).hexdigest()}
            else:
                conv = next(n for n in optimized.graph.node if n.name == original_name + "_PW")
                reorder = producers[conv.input[0]]
                assert reorder.op_type == "ReorderOutput"
                chain = [reorder, conv]
                packing = None
            chain_details = [details(n) for n in chain]
            variant["blocks"][original_name] = {"chain": chain_details,
                "sum_node_median_us": sum(n["median_profile_us"] for n in chain_details),
                "weight_layout": packing}
        report["variants"][name] = variant
    # Explain why an isolated NCHW operator benchmark differs from its full-graph context.
    from try_pointwise_avx2 import isolated
    node = source_nodes[selected[0]]
    isolated_graph = isolated([1, 64, 300, 2], original_weights[node.input[1]],
                              original_weights[node.input[2]], False)
    opts = bench.options()
    opts.optimized_model_filepath = str(DEST / "isolated_ort_optimized.onnx")
    opts.log_severity_level = 3
    isolated_session = ort.InferenceSession(isolated_graph.SerializeToString(), opts,
                                           providers=["CPUExecutionProvider"])
    report["isolated_ort_optimized_nodes"] = [
        {"name": n.name, "op": n.op_type, "domain": n.domain}
        for n in onnx.load(opts.optimized_model_filepath).graph.node]
    del isolated_session
    (DEST / "analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
