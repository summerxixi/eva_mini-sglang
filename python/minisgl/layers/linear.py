from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import div_even

from .base import BaseOP


class _LinearTPImpl(BaseOP):
    """Real implementation of a linear layer with tensor parallelism."""

    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
    ):
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        self.weight = torch.empty(local_osize, local_isize)
        self.bias = torch.empty(local_osize) if has_bias else None
        self.weight_scale: torch.Tensor | None = None  # per-channel scale for INT8
        self._use_fused = True  # use fused dequant+GEMM kernel when possible

    def quantize_weight(self) -> None:
        """Convert FP16 weight to INT8 (per-channel symmetric quantization)."""
        with torch.no_grad():
            scale = self.weight.abs().max(dim=1, keepdim=True).values / 127.0
            scale = scale.clamp(min=1e-12).to(torch.float16)
            weight_int8 = (self.weight / scale).round().to(torch.int8)
            self.weight = weight_int8
            self.weight_scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_scale is not None:
            if self._use_fused and x.shape[0] == 1:
                # Fused dequant+GEMM (decode path): 省 HBM 带宽 + CUDA Graph 兼容
                from minisgl.kernel.triton.w8a16_fused_gemm import w8a16_linear

                return w8a16_linear(x, self.weight, self.weight_scale, self.bias)
            # Dequant + cuBLAS GEMM (prefill path): cuBLAS 对大矩阵更优
            return F.linear(x, _dequant_if_needed(self, x), self.bias)
        return F.linear(x, self.weight, self.bias)


def _dequant_if_needed(layer: _LinearTPImpl, x: torch.Tensor) -> torch.Tensor:
    """Helper: dequantize INT8 weight if quantized, else use raw weight."""
    if layer.weight_scale is not None:
        w = layer.weight.to(torch.float16, non_blocking=True) * layer.weight_scale
        if x.dtype != torch.float16:
            w = w.to(x.dtype, non_blocking=True)
        return w
    return layer.weight


class LinearReplicated(_LinearTPImpl):
    """
    Linear layer where weights are replicated (not sharded) across all TP ranks.
    Each GPU holds the full weight matrix.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        super().__init__(
            full_isize=input_size,
            full_osize=output_size,
            local_isize=input_size,
            local_osize=output_size,
            has_bias=has_bias,
        )


class LinearColParallelMerged(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        has_bias: bool,
    ):
        # check that all output sizes are divisible by tp_size
        tp_info = get_tp_info()
        tp_output_sizes = [div_even(size, tp_info.size) for size in output_sizes]
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        super().__init__(input_size, output_size, input_size, tp_output_size, has_bias)


class LinearQKVMerged(_LinearTPImpl):
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()

        local_num_qo = div_even(num_qo_heads, tp_info.size)
        local_num_kv = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        full_isize = hidden_size
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        local_isize = hidden_size
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)


class LinearOProj(_LinearTPImpl):
    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        tp_info = get_tp_info()
        full_isize = input_size
        full_osize = output_size
        local_isize = div_even(input_size, tp_info.size)
        local_osize = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, _dequant_if_needed(self, x), self.bias)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y


class LinearRowParallel(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()
        local_input_size = div_even(input_size, tp_info.size)
        local_output_size = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(input_size, output_size, local_input_size, local_output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, _dequant_if_needed(self, x), self.bias)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y
