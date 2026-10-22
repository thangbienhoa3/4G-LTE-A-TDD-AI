"""Dynamic optional-SRS CPU inference with a bounded cache of bound workspaces."""
from __future__ import annotations

from collections import OrderedDict

import onnxruntime as ort

from deployment.optional_srs_numpy_io import OptionalSrsNumpyIO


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
    """One dynamic CPU session with LRU workspace cache keyed by (Rx,K).

    At most max_workspaces entries are retained by the cache. Caller-held
    entries/outputs can keep evicted buffers alive. Use a separate runner per
    concurrent worker, consume or copy aliased outputs before reuse, and do not
    replace/resize bound arrays. No padding or model conversion is performed.
    """

    def __init__(self, model_path, *, custom_op_libraries=(), max_workspaces: int = 4):
        if isinstance(max_workspaces, bool) or not isinstance(max_workspaces, int) or max_workspaces < 1:
            raise ValueError("max_workspaces must be a positive integer")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        for library in custom_op_libraries:
            options.register_custom_ops_library(str(library))
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.max_workspaces = max_workspaces
        self._workspaces = OrderedDict()

    def workspace(self, receivers: int, subcarriers: int):
        """Return/reuse a bound workspace; a cache miss allocates and binds once."""
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (receivers, subcarriers)):
            raise ValueError("receivers and subcarriers must be positive integers")
        key = (receivers, subcarriers)
        if key not in self._workspaces:
            entry = BoundOptionalSrsWorkspace(self.session, *key)
            self._workspaces[key] = entry
            if len(self._workspaces) > self.max_workspaces:
                self._workspaces.popitem(last=False)
        self._workspaces.move_to_end(key)
        return self._workspaces[key]
