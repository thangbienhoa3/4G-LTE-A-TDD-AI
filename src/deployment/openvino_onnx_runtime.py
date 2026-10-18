"""Reusable PyTorch-checkpoint to ONNX conversion and OpenVINO execution."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
import torch
from torch import nn


ModelLoader = Callable[[Mapping[str, Any]], tuple[nn.Module, int]]


class PtToOnnxConverter:
    """Export a checkpoint to ONNX without assuming a checkpoint/model name.

    ``model_loader`` isolates application-specific checkpoint reconstruction.
    It receives the deserialized checkpoint and returns the model plus its
    input feature count.
    """

    def __init__(
        self,
        model_loader: ModelLoader,
        *,
        opset_version: int = 17,
        input_name: str = "input",
        output_name: str = "output",
    ) -> None:
        self.model_loader = model_loader
        self.opset_version = opset_version
        self.input_name = input_name
        self.output_name = output_name

    def convert(
        self,
        checkpoint_path: str | Path,
        output_path: str | Path,
        input_shape: tuple[int, ...],
    ) -> Path:
        """Load ``checkpoint_path`` and export it to the requested ONNX path."""

        checkpoint_path = Path(checkpoint_path)
        output_path = Path(output_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model, feature_count = self.model_loader(checkpoint)
        model.eval()
        if hasattr(model, "fused_for_inference"):
            model = model.fused_for_inference()

        if len(input_shape) < 2 or input_shape[1] != feature_count:
            raise ValueError(
                f"input_shape has {input_shape[1] if len(input_shape) > 1 else 0} "
                f"features; model requires {feature_count}."
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        example = torch.zeros(input_shape, dtype=torch.float32)
        torch.onnx.export(
            model,
            (example,),
            output_path,
            input_names=[self.input_name],
            output_names=[self.output_name],
            dynamic_axes={
                self.input_name: {0: "batch", 2: "subcarriers"},
                self.output_name: {0: "batch", 2: "subcarriers"},
            },
            opset_version=self.opset_version,
            do_constant_folding=True,
            dynamo=False,
        )

        import onnx

        onnx.checker.check_model(onnx.load(output_path))
        return output_path


class OpenVinoOnnxRuntime:
    """Compile and execute any ONNX model through OpenVINO Runtime."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "CPU",
        config: Mapping[str, str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if self.model_path.suffix.lower() not in {".onnx", ".xml"}:
            raise ValueError(
                f"Expected an ONNX or OpenVINO IR model, received: {self.model_path}"
            )
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)

        self.core = ov.Core()
        self.model = self.core.read_model(self.model_path)
        self.compiled_model = self.core.compile_model(
            self.model, device, dict(config or {})
        )
        self.request = self.compiled_model.create_infer_request()
        self.input_port = self.compiled_model.input(0)
        self.output_port = self.compiled_model.output(0)

    @property
    def input_shape(self) -> tuple[int, ...]:
        """Return the static dimensions, using -1 for dynamic dimensions."""

        return tuple(
            -1 if dimension.is_dynamic else dimension.get_length()
            for dimension in self.input_port.partial_shape
        )

    def infer(self, inputs: np.ndarray) -> np.ndarray:
        """Run synchronous inference and return the first output as an array."""

        values = np.ascontiguousarray(inputs, dtype=np.float32)
        result = self.request.infer({self.input_port: values})
        return np.asarray(result[self.output_port])

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        return self.infer(inputs)
