"""Optional-SRS CPU inference with verified static routes and bounded workspaces."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import ctypes
import hashlib
import json
import os
import platform
import warnings

import onnxruntime as ort

from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO


def supports_student_avx2():
    """Check OS-enabled AVX2 before loading the Windows AVX2 custom library."""
    return os.name == "nt" and bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))


class BoundOptionalSrsWorkspace:
    """One (Rx,K) workspace; outputs alias buffers overwritten by the next run.

    Use prepare -> run -> restore, or infer for the complete sequence. This
    workspace is synchronous and must not be shared by concurrent callers.
    """

    def __init__(self, session, receivers: int, subcarriers: int):
        self.io = OptionalSrsNumpyIO(subcarriers, receivers)
        self.session = session
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if {item.name for item in inputs} != set(self.io.feed) or len(outputs) != 1:
            raise ValueError("Expected optional-SRS inputs dmrs/srs/doppler and one output")
        for item, array in [(item, self.io.feed[item.name]) for item in inputs] + [(outputs[0], self.io.output)]:
            if (item.type != "tensor(float)" or len(item.shape) != array.ndim
                    or any(isinstance(d, int) and d != actual for d, actual in zip(item.shape, array.shape))):
                raise ValueError(f"Incompatible FP32 shape for {item.name}: {item.shape}")
        self.binding = session.io_binding()
        for name, array in self.io.feed.items():
            self.binding.bind_cpu_input(name, array)
        self._output_value = ort.OrtValue.ortvalue_from_numpy(self.io.output, "cpu", 0)
        self.binding.bind_ortvalue_output(outputs[0].name, self._output_value)

    def run(self):
        """Run only ORT on prepared inputs; return normalized FP32 [1,R,2,K,14]."""
        if not self.io._prepared:
            raise ValueError("Prepare valid observations before running inference")
        self.session.run_with_iobinding(self.binding)
        return self.io.output

    def infer(self, *observations):
        """Prepare receiver observations and return aliased physical complex64 output."""
        self.io.prepare(*observations)
        self.run()
        return self.io.restore()


class OptionalSrsOrt:
    """CPU inference with automatic student specialization and an LRU workspace cache.

    The default model is best_optional_student.onnx. A verified student_cpu bundle
    routes Rx=1,K=300 through the verified FP32 AVX2/FMA executor when available,
    or the preceding static residual fusion. Other
    shapes use the original dynamic session; optimize_student=False disables routing.

    At most max_workspaces entries are retained by the cache. Caller-held
    entries/outputs can keep evicted buffers alive. Use a separate runner per
    concurrent worker, consume or copy aliased outputs before reuse, and do not
    replace/resize bound arrays. No padding or model conversion is performed.
    """

    def __init__(self, model_path=None, *, custom_op_libraries=(), max_workspaces: int = 4,
                 optimize_student: bool = True):
        if isinstance(max_workspaces, bool) or not isinstance(max_workspaces, int) or max_workspaces < 1:
            raise ValueError("max_workspaces must be a positive integer")
        if model_path is None:
            model_path = Path(__file__).resolve().parents[2] / "artifacts/models/best_optional_student.onnx"
        model_path = Path(model_path)
        self._static_session = None
        self._static_path = None
        self._fusion_library = None
        self.optimization_mode = "dynamic_bound"
        self.optimization_reason = "No matching student deployment bundle"
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        for library in custom_op_libraries:
            options.register_custom_ops_library(str(library))
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self._options = options
        if optimize_student and not custom_op_libraries:
            self._configure_student_bundle(model_path)
        self.max_workspaces = max_workspaces
        self._workspaces = OrderedDict()

    def _configure_student_bundle(self, source):
        """Use only a bundle matching source weights and the consuming ORT version."""
        bundle = source.parent / "student_cpu"
        manifest_path = bundle / "manifest.json"
        if not manifest_path.is_file():
            return
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["source_sha256"] != digest(source):
                return
            if manifest["shape"] != [1, 1, 300] or manifest["ort_version"] != ort.__version__:
                raise ValueError("Student bundle shape or ORT version mismatch; rebuild bundle")
            # Fixed filenames prevent manifest paths from selecting arbitrary libraries.
            for name in ("static.onnx", "fused.onnx", "fusion.dll"):
                if manifest["files"][name] != digest(bundle / name):
                    raise ValueError(f"Student bundle integrity mismatch: {name}")
            avx2 = supports_student_avx2()
            self._static_path = bundle / ("fused.onnx" if avx2 else "static.onnx")
            self._fusion_library = bundle / "fusion.dll" if avx2 else None
            self.optimization_mode = "static_avx2_bound" if avx2 else "static_bound"
            self.optimization_reason = "Verified bundle; static route for Rx=1,K=300"
            if avx2 and "fast" in manifest:
                self._configure_fast_bundle(bundle, manifest["fast"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.optimization_reason = str(error)
            warnings.warn(f"Student CPU optimization unavailable: {error}", RuntimeWarning, stacklevel=2)

    def _configure_fast_bundle(self, bundle, manifest):
        """Use the exact-output executor only on its verified CPU/runtime build."""
        try:
            for name in ("fast.onnx", "fast.dll"):
                if manifest["files"][name] != hashlib.sha256((bundle / name).read_bytes()).hexdigest():
                    raise ValueError(f"Fast student integrity mismatch: {name}")
            if manifest["ort_build_sha256"] != hashlib.sha256(ort.get_build_info().encode()).hexdigest():
                raise ValueError("Fast student ORT build mismatch; rebuild bundle")
            # Reject incompatible artifacts before loading a native module. The
            # DLL checks CPUID/OS-enabled AVX2/FMA again during ORT registration.
            if manifest["cpu"] != platform.processor() or manifest["machine"] != platform.machine():
                raise ValueError("Fast student CPU mismatch; rebuild bundle on target")
            self._static_path = bundle / "fast.onnx"
            self._fusion_library = bundle / "fast.dll"
            self.optimization_mode = "static_avx2_executor_bound"
            self.optimization_reason = "Verified exact-output AVX2/FMA executor for Rx=1,K=300"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            self.optimization_reason = f"Static residual fusion retained: {error}"
            warnings.warn(f"Fast student unavailable: {error}", RuntimeWarning, stacklevel=2)

    def _workspace_session(self, receivers, subcarriers):
        """Create the specialized session lazily; other shapes keep dynamic inference."""
        if (receivers, subcarriers) != (1, 300) or self._static_path is None:
            return self.session
        if self._static_session is None:
            try:
                # Keep custom registration separate from the original dynamic session.
                if self._fusion_library is not None:
                    self._options.register_custom_ops_library(str(self._fusion_library))
                self._static_session = ort.InferenceSession(
                    str(self._static_path), self._options, providers=["CPUExecutionProvider"])
            except Exception as error:
                self._static_path = None
                self.optimization_mode = "dynamic_bound"
                self.optimization_reason = str(error)
                warnings.warn(f"Student CPU session fell back to dynamic: {error}", RuntimeWarning, stacklevel=2)
                return self.session
        return self._static_session

    def workspace(self, receivers: int, subcarriers: int):
        """Return/reuse a bound workspace; a cache miss allocates and binds once."""
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (receivers, subcarriers)):
            raise ValueError("receivers and subcarriers must be positive integers")
        key = (receivers, subcarriers)
        if key not in self._workspaces:
            entry = BoundOptionalSrsWorkspace(self._workspace_session(*key), *key)
            self._workspaces[key] = entry
            if len(self._workspaces) > self.max_workspaces:
                self._workspaces.popitem(last=False)
        self._workspaces.move_to_end(key)
        return self._workspaces[key]
