"""Runs a network on TensorRT, NVIDIA's optimised inference engine."""
import io
from pathlib import Path

import tensorrt as trt
import torch
from torch import nn

ENGINE_DIR = Path("data/models/engines")


class TensorRtNetwork:
    """Drop-in replacement for a half-precision network with one input and one output.

    Building takes under a minute and is cached until the weights change.
    """

    def __init__(self, network: nn.Module, weights: Path, input_width: int, max_batch: int):
        self.network, self.max_batch = network, max_batch
        self.path = ENGINE_DIR / f"{weights.stem}_{input_width}_b{max_batch}.engine"
        self.weights = weights
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.engine = self.context = None

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        batch = batch.contiguous()
        if self.engine is None:
            self._load(batch)
        self.context.set_input_shape("images", tuple(batch.shape))
        output = torch.empty(tuple(self.context.get_tensor_shape("output")), dtype=torch.half, device="cuda")
        self.context.set_tensor_address("images", batch.data_ptr())
        self.context.set_tensor_address("output", output.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT inference failed")
        return output

    def _load(self, example: torch.Tensor) -> None:
        if not self.path.exists() or self.path.stat().st_mtime < self.weights.stat().st_mtime:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(self._build(example))
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(self.path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.network = None  # frees the PyTorch copy

    def _build(self, example: torch.Tensor) -> bytes:
        onnx_file = io.BytesIO()
        torch.onnx.export(self.network, (example[:1],), onnx_file, dynamo=False, opset_version=17,
                          input_names=["images"], output_names=["output"],
                          dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}})
        builder = trt.Builder(self.logger)
        graph = builder.create_network()
        parser = trt.OnnxParser(graph, self.logger)
        if not parser.parse(onnx_file.getvalue()):
            raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
        profile, shape = builder.create_optimization_profile(), tuple(example.shape[1:])
        profile.set_shape("images", (1, *shape), (self.max_batch, *shape), (self.max_batch, *shape))
        config = builder.create_builder_config()
        config.add_optimization_profile(profile)
        engine = builder.build_serialized_network(graph, config)
        if engine is None:
            raise RuntimeError("TensorRT could not build the engine")
        return bytes(engine)
