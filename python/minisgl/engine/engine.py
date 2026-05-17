from __future__ import annotations

"""
模块说明（中文）：
- 作用：封装模型加载、KV-cache 管理、CUDA 流与图运行（GraphRunner），对外提供 `forward_batch` 等接口供 `Scheduler` 调用以执行 GPU 推理。
- 谁调用：`Scheduler` 在 `_forward()` 中创建 `ForwardInput` 后会调用 `Engine.forward_batch()`（或类似接口）来执行实际的模型前向计算。
- 主要职责：
    - 初始化模型权重与分布式/半精度环境
    - 管理 KV cache、page table 与内存分配
    - 提供图编译/运行（GraphRunner）以加速批次推理
    - 返回 `ForwardOutput`（包含 GPU 上的下一个 tokens 及拷贝完成事件）
- 数据流（简要）：
    Scheduler -> Engine.forward_batch(batch, sample_args) -> GPU 执行 -> 返回 ForwardOutput
"""

from datetime import timedelta
from typing import Any, Dict, NamedTuple, Tuple

import torch
import torch.nn.functional as F
from minisgl.attention import create_attention_backend
from minisgl.core import Batch, Context, Req, set_global_ctx
from minisgl.distributed import destroy_distributed, enable_pynccl_distributed, set_tp_info
from minisgl.kvcache import create_kvcache_pool
from minisgl.layers import BaseOP, set_rope_device
from minisgl.models import create_model, load_weight
from minisgl.moe import create_moe_backend
from minisgl.utils import div_even, init_logger, is_sm90_supported, is_sm100_supported, torch_dtype

from .config import EngineConfig
from .graph import GraphRunner, get_free_memory, mem_GB
from .sample import BatchSamplingArgs, Sampler

logger = init_logger(__name__)


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event


class Engine:
    def __init__(self, config: EngineConfig):
        assert not torch.cuda.is_initialized()
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        _adjust_config(config)

        self.device = torch.device(f"cuda:{config.tp_info.rank}")
        torch.cuda.set_device(self.device)
        torch.manual_seed(42)
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype
        self.ctx = Context(config.page_size)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        init_free_memory = self._sync_get_memory()[1]
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # ======================= Model initialization ========================
        set_rope_device(self.device)
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        self.model.load_state_dict(self._load_weight_state_dict(config))

        # ======================= INT8 quantization ========================
        if config.enable_int8:
            self._apply_int8_quantization()

        # ======================= lm_head offload to CPU ========================
        self.cpu_lm_head_weight: torch.Tensor | None = None
        self.cpu_lm_head_bias: torch.Tensor | None = None
        if config.offload_lm_head:
            self._offload_lm_head()

        # ======================= KV cache initialization ========================
        self.num_pages = self._determine_num_pages(init_free_memory, config)
        num_tokens = self.num_pages * config.page_size
        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(
            model_config=config.model_config,
            num_pages=self.num_pages + 1,  # +1 for dummy page
            page_size=config.page_size,
            device=self.device,
            dtype=self.dtype,
        )

        # ======================= CPU swap for KV cache ========================
        self.cpu_swap = None
        if config.kv_swap_cpu_pages > 0:
            from minisgl.kvcache.cpu_swap import CpuSwapManager

            self.cpu_swap = CpuSwapManager(
                capacity_pages=config.kv_swap_cpu_pages,
                kv_cache=self.kv_cache,
                dtype=self.dtype,
            )
            # Estimate per-page size in bytes
            k0 = self.kv_cache.k_cache(0)
            page_bytes = k0[0].numel() * k0[0].element_size() * 2 * config.model_config.num_layers
            swap_mb = config.kv_swap_cpu_pages * page_bytes / (1024 * 1024)
            logger.info_rank0(
                f"CPU swap enabled: {config.kv_swap_cpu_pages} pages ({swap_mb:.0f} MB)"
            )

        # ======================= Page table initialization ========================
        # NOTE: 1. aligned to 128 bytes; 2. store raw locations instead of pages
        self.max_seq_len = min(config.max_seq_len, num_tokens)
        aligned_max_seq_len = _align_up_32(self.max_seq_len)
        self.ctx.page_table = self.page_table = torch.zeros(  # + 1 for dummy request
            (config.max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )

        # ======================= Attention & MoE backend initialization ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        if config.model_config.is_moe:
            self.ctx.moe_backend = self.moe_backend = create_moe_backend(config.moe_backend)

        # ======================= Sampler initialization ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        # ======================= Graph capture initialization ========================
        self.dummy_req = Req(
            input_ids=torch.tensor([0], dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=init_free_memory,
            max_seq_len=aligned_max_seq_len,
            vocab_size=config.model_config.vocab_size,
            dummy_req=self.dummy_req,
            hidden_size=config.model_config.hidden_size,
            capture_hidden=config.offload_lm_head,
        )

        # CPU pinned buffer for lm_head offload hidden states
        self._cpu_hidden_buf: torch.Tensor | None = None
        if config.offload_lm_head:
            self._cpu_hidden_buf = torch.empty(
                config.max_running_req + 1,
                config.model_config.hidden_size,
                dtype=self.dtype,
                pin_memory=True,
            )

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            max_bytes = (
                config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
            )
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        return tp_cpu_group

    def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
        if config.use_dummy_weight:
            return {
                k: torch.randn_like(v, device=self.device)
                for k, v in self.model.state_dict().items()
            }
        else:
            return {k: v.to(self.dtype) for k, v in load_weight(config.model_path, self.device)}

    def _determine_num_pages(self, old_free_memory: int, config: EngineConfig) -> int:
        new_free_memory = self._sync_get_memory()[1]
        cache_per_page = (
            2  # key + value
            * config.model_config.head_dim
            * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)
            * config.page_size
            * self.dtype.itemsize
            * config.model_config.num_layers
        )
        num_pages = config.num_page_override
        if num_pages is None:
            model_memory = old_free_memory - new_free_memory
            available_memory = int(config.memory_ratio * old_free_memory) - model_memory
            num_pages = available_memory // cache_per_page

        assert num_pages > 1, "Not enough memory for KV cache, try reducing --num-pages"
        num_tokens = num_pages * config.page_size
        real_kv_size = num_pages * cache_per_page
        logger.info(f"Allocating {num_tokens} tokens for KV cache, K + V = {mem_GB(real_kv_size)}")
        return num_pages

    def _apply_int8_quantization(self) -> None:
        """Quantize all linear layer weights to INT8 in-place."""
        from minisgl.layers.linear import _LinearTPImpl

        count = 0
        visited = set()

        def _walk(module: object) -> None:
            nonlocal count
            if id(module) in visited:
                return
            visited.add(id(module))
            for attr in module.__dict__.values():
                if isinstance(attr, _LinearTPImpl):
                    attr.quantize_weight()
                    count += 1
                elif isinstance(attr, BaseOP):
                    _walk(attr)
                elif isinstance(attr, (list, tuple)):
                    for item in attr:
                        if isinstance(item, BaseOP):
                            _walk(item)

        _walk(self.model)
        logger.info_rank0(f"INT8量化完成, 已转换 {count} 个线性层")

    def _offload_lm_head(self) -> None:
        """Move lm_head weights to CPU and free GPU memory."""
        lm_head = self.model.lm_head
        # If weights are tied with embedding, we need a separate CPU copy
        if lm_head.tied_embedding is not None:
            self.cpu_lm_head_weight = lm_head.tied_embedding.weight.data.cpu().clone()
            self.cpu_lm_head_bias = lm_head.bias.data.cpu().clone() if lm_head.bias is not None else None
        else:
            self.cpu_lm_head_weight = lm_head.weight.data.cpu()
            self.cpu_lm_head_bias = lm_head.bias.data.cpu() if lm_head.bias is not None else None
            # Free GPU memory occupied by lm_head weights
            lm_head.weight = torch.empty(0, device=self.device)
            if lm_head.bias is not None:
                lm_head.bias = None
        logger.info_rank0(
            f"lm_head offloaded to CPU: weight {list(self.cpu_lm_head_weight.shape)}, "
            f"dtype={self.cpu_lm_head_weight.dtype}"
        )

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks."""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        free_memory = get_free_memory(self.device)
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        assert torch.cuda.current_stream() == self.stream
        with self.ctx.forward_batch(batch):
            if self.graph_runner.can_use_cuda_graph(batch):
                output = self.graph_runner.replay(batch)  # hidden or logits
            elif self.cpu_lm_head_weight is not None:
                output = self.model.forward_hidden()
            else:
                output = self.model.forward()

        for req in batch.reqs:
            req.complete_one()

        if self.cpu_lm_head_weight is not None:
            # Offloaded path: CPU lm_head + sampling
            bs = batch.size
            # For prefill, select last hidden state per request
            if batch.is_prefill:
                indices = batch.attn_metadata.get_last_indices(bs)
                hidden_for_lm = output[indices].contiguous()
            else:
                hidden_for_lm = output[:bs]
            # Async D2H copy of hidden states to CPU pinned buffer
            self._cpu_hidden_buf[:bs].copy_(hidden_for_lm, non_blocking=True)
            # Sync stream before CPU access
            self.stream.synchronize()
            # CPU lm_head projection (use fp32 for CPU matmul stability)
            cpu_logits = F.linear(
                self._cpu_hidden_buf[:bs].float(),
                self.cpu_lm_head_weight.float(),
                self.cpu_lm_head_bias.float() if self.cpu_lm_head_bias is not None else None,
            )
            next_tokens = self.sampler.sample_cpu(cpu_logits, args)
        else:
            next_tokens = self.sampler.sample(output[: batch.size], args)

        next_tokens_gpu = next_tokens.to(torch.int32)
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        copy_done_event.record(self.stream)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    def shutdown(self) -> None:
        self.graph_runner.destroy_cuda_graphs()
        torch.distributed.destroy_process_group()
        destroy_distributed()


def _align_up_32(num: int) -> int:
    return (num + 31) // 32 * 32


def _adjust_config(config: EngineConfig):
    def override(attr: str, value: Any):  # this is dangerous, use with caution
        object.__setattr__(config, attr, value)

    if config.attention_backend == "auto":
        backend = "trtllm" if is_sm100_supported() else ("fa,fi" if is_sm90_supported() else "fi")
        override("attention_backend", backend)
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")

    if "trtllm" in config.attention_backend and config.page_size not in [16, 32, 64]:
        override("page_size", 64)
        logger.warning_rank0("Page size is overridden to 64 for TRTLLM backend")

    if config.model_config.is_moe and config.moe_backend == "auto":
        override("moe_backend", "fused")
        logger.info_rank0(f"Auto-selected MoE backend: {config.moe_backend}")
