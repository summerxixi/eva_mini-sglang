from __future__ import annotations

from typing import TYPE_CHECKING, List, NamedTuple, NoReturn, Set, Tuple, TypeAlias

import torch
from minisgl.core import Batch, Req
from minisgl.env import ENV
from minisgl.message import (
    AbortBackendMsg,
    BaseBackendMsg,
    BatchBackendMsg,
    DetokenizeMsg,
    ExitMsg,
    UserMsg,
)
from minisgl.utils import init_logger, load_tokenizer

from .cache import CacheManager
from .config import SchedulerConfig
from .decode import DecodeManager
from .io import SchedulerIOMixin
from .prefill import ChunkedReq, PrefillManager
from .table import TableManager

if TYPE_CHECKING:
    from minisgl.engine import BatchSamplingArgs, ForwardOutput


logger = init_logger(__name__)

Indice2D: TypeAlias = Tuple[torch.Tensor, torch.Tensor]


# For overlap scheduling, we also need to cache some other data to avoid IMA
class ForwardInput(NamedTuple):
    batch: Batch
    sample_args: BatchSamplingArgs
    input_tuple: Indice2D  # (token_mapping, positions)
    write_tuple: Indice2D  # (req_mapping, seq_lens or 0)


ForwardData: TypeAlias = "Tuple[ForwardInput, ForwardOutput]"


class Scheduler(SchedulerIOMixin):
    def __init__(self, config: SchedulerConfig):
        from minisgl.engine import Engine

        self.engine = Engine(config)

        # use another stream to overlap metadata processing with computation
        self.device = self.engine.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)
        torch.cuda.set_stream(self.stream)

        # initialize other managers
        self.table_manager = TableManager(config.max_running_req, self.engine.page_table)

        # 获取 CPU swap 管理器（可能为 None）
        cpu_swap = getattr(self.engine, 'cpu_swap', None)

        self.cache_manager = CacheManager(
            self.engine.num_pages, config.page_size, self.engine.page_table, config.cache_type,
            cpu_swap=cpu_swap,
            swap_out_cb=self._swap_out_victims,  # 注册抢占回调
        )
        self.decode_manager = DecodeManager(config.page_size)
        self.prefill_manager = PrefillManager(
            self.cache_manager, self.table_manager, self.decode_manager
        )

        # some alias for easy access
        self.finished_reqs: Set[Req] = set()
        self.tokenizer = load_tokenizer(config.model_path)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.token_pool = self.table_manager.token_pool
        self.prefill_budget = config.max_extend_tokens
        # self.config = config

        # 被抢占（swap out）的请求，等待 resume
        self.swapped_reqs: Set[Req] = set()

        # Initialize the I/O mixin
        super().__init__(config, self.engine.tp_cpu_group)

    def run_when_idle(self) -> None:
        """Called when the scheduler is idle to perform background tasks."""
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")
        self.cache_manager.check_integrity()

    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
        """
        The main loop of overlapping scheduling and execution.

        It will overlap the execution of current batch and processing of last batch's results,
        which can effectively hide CPU latency and improve GPU utilization.
        """
        blocking = not (
            last_data is not None  # don't block if we have a batch to be processed
            or self.prefill_manager.runnable
            or self.decode_manager.runnable
        )
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            with self.engine_stream_ctx:  # run the batch in the engine's stream
                self.engine.stream.wait_stream(self.stream)
                ongoing_data = (forward_input, self._forward(forward_input))

        self._process_last_data(last_data)
        return ongoing_data

    def normal_loop(self) -> None:
        blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            ongoing_data = (forward_input, self._forward(forward_input))

        self._process_last_data(ongoing_data)

    @torch.inference_mode()
    def run_forever(self) -> NoReturn:
        if ENV.DISABLE_OVERLAP_SCHEDULING:
            with self.engine_stream_ctx:
                self.engine.stream.wait_stream(self.stream)
                while True:
                    self.normal_loop()
        else:
            assert torch.cuda.current_stream() == self.stream
            data = None
            while True:
                data = self.overlap_loop(data)

    def shutdown(self) -> None:
        torch.cuda.synchronize(self.device)
        self.sync_all_ranks()
        self.engine.shutdown()

    def _process_last_data(self, last_data: ForwardData | None) -> None:
        if last_data is None:
            return

        batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]
        copy_done.synchronize()
        reply: List[DetokenizeMsg] = []
        new_finished_reqs: Set[Req] = set()
        with self.cache_manager.lazy_free_region():
            for i, req in enumerate(batch.reqs):
                if isinstance(req, ChunkedReq):
                    continue
                next_token = next_tokens_cpu[i]
                req.append_host(next_token.unsqueeze(0))
                next_token = int(next_token.item())
                finished = not req.can_decode
                if not req.sampling_params.ignore_eos:
                    finished |= next_token == self.eos_token_id
                reply.append(DetokenizeMsg(uid=req.uid, next_token=next_token, finished=finished))

                # NOTE: overlap scheduling may make the request freed twice, skip second free
                if finished and req not in self.finished_reqs:
                    self.decode_manager.remove_req(req)
                    self._free_req_resources(req)
                    new_finished_reqs.add(req)
                elif batch.is_prefill:  # for prefill, non-chunk req, cache the prefix
                    self.cache_manager.cache_req(req, finished=False)

        self.finished_reqs = new_finished_reqs
        self.send_result(reply)

    def _process_one_msg(self, msg: BaseBackendMsg) -> None:
        if isinstance(msg, BatchBackendMsg):
            for msg in msg.data:
                self._process_one_msg(msg)
        elif isinstance(msg, ExitMsg):
            raise KeyboardInterrupt
        elif isinstance(msg, UserMsg):
            logger.debug_rank0("Received user msg: %s", msg)
            input_len, max_seq_len = len(msg.input_ids), self.engine.max_seq_len
            max_output_len = max_seq_len - input_len
            if max_output_len <= 0:
                return logger.warning_rank0(
                    f"Input sequence length {input_len} exceeds {max_seq_len}, "
                    f"request {msg.uid} is dropped."
                )
            if msg.sampling_params.max_tokens > max_output_len:
                msg.sampling_params.max_tokens = max_output_len
                logger.warning_rank0(
                    f"Adjust max_tokens to {max_output_len} for request {msg.uid}."
                )
            self.prefill_manager.add_one_req(msg)
        elif isinstance(msg, AbortBackendMsg):
            logger.debug_rank0("Aborting request %d", msg.uid)
            # 先检查正常运行的请求
            req_to_free = self.prefill_manager.abort_req(msg.uid)
            req_to_free = req_to_free or self.decode_manager.abort_req(msg.uid)
            if req_to_free is not None:
                self._free_req_resources(req_to_free)
            else:
                # 可能是一个被 swap out 的请求
                self._abort_swapped_req(msg.uid)
        else:
            logger.error(f"Unknown message type: {type(msg)}")
            raise NotImplementedError

    def _free_req_resources(self, req: Req) -> None:
        self.table_manager.free(req.table_idx)
        self.cache_manager.cache_req(req, finished=True)

    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        self.engine.graph_runner.pad_batch(batch)
        self.cache_manager.allocate_paged(batch.reqs)
        # Ensure any CPU-swapped pages needed by this batch are restored to GPU
        self.cache_manager.ensure_pages_on_gpu(batch.reqs)
        batch.positions = _make_positions(batch, self.device)
        input_mapping = _make_input_tuple(batch, self.device)
        write_mapping = _make_write_tuple(batch, self.device)
        batch.out_loc = self.engine.page_table[input_mapping]
        self.engine.attn_backend.prepare_metadata(batch)
        return ForwardInput(
            batch=batch,
            sample_args=self.engine.sampler.prepare(batch),
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )

    def _schedule_next_batch(self) -> ForwardInput | None:
        # TODO: support other policies: e.g. DECODE first
        batch = (
            self.prefill_manager.schedule_next_batch(self.prefill_budget)
            or self.decode_manager.schedule_next_batch()
        )
        if batch is None:
            # 没有准备好的 batch，但可能有被 swap 出去的请求需要恢复
            self._try_resume_swapped()
            return None

        return self._prepare_batch(batch) if batch else None

    # ------------------------------------------------------------------
    # 抢占 (Preemption) 相关
    # ------------------------------------------------------------------

    def _select_victim(self) -> Req | None:
        """
        从正在 decode 的请求中选一个受害者，用于抢占。

        选择策略：当前最简单的策略——选 running_reqs 里最早加入的。
        以后可以改成更复杂的策略（比如按优先级、按使用 token 数等）。

        Returns:
            Req 或者 None（没有可抢占的请求时）
        """
        decode_reqs = list(self.decode_manager.running_reqs)
        if not decode_reqs:
            return None
        # 简单策略：选 table_idx 最小的（最早分配的）
        return min(decode_reqs, key=lambda r: r.table_idx)

    def _swap_out_victims(self, deficit: int) -> int:
        """
        把正在 decode 的请求 swap out 到 CPU，释放 GPU 页。

        数据流:
          1. 读 victim 的 page_table → 拿到所有 GPU 页号
          2. cpu_swap.evict(页号列表)  → D2H 保存到 CPU
          3. 对每页 pin()  → 防止 FIFO 覆盖
          4. cache_manager._free()  → 释放 GPU 页到 free_slots
          5. decode_manager.remove_req() → 不再调度
          6. 加入 swapped_reqs → 等待 resume

        这个函数被 cache_manager._allocate() 作为 callback 调用，
        当 prefix_cache.evict() 释放的页还不够时触发。

        Args:
            deficit: 还需要多少页

        Returns:
            实际释放的页数（0 表示没能释放任何页）
        """
        cpu_swap = self.cache_manager.cpu_swap
        if cpu_swap is None:
            return 0

        pages_freed = 0
        while pages_freed < deficit:
            victim = self._select_victim()
            if victim is None:
                break

            # 读 victim 的 page_table，收集它占用的 GPU 页号
            # page_table 存的是 token 级的页号，如 [0,0,1,1,2,2,...] (page_size=2)
            row = self.engine.page_table[victim.table_idx, :victim.device_len]
            unique_pages = row.unique()
            unique_pages = unique_pages[unique_pages >= 0]  # 过滤掉无效页 (-1)
            n_pages = len(unique_pages)

            # Step 1: D2H 保存到 CPU swap
            cpu_swap.evict(unique_pages)

            # Step 2: pin 住，防止 FIFO 在 restore 前覆盖
            for p in unique_pages.tolist():
                cpu_swap.pin(p)

            # Step 3: 释放 GPU 页到 free_slots
            self.cache_manager._free(row)

            # Step 4: 从 decode 调度中移除
            self.decode_manager.remove_req(victim)
            self.swapped_reqs.add(victim)

            pages_freed += n_pages
            logger.info_rank0(
                f"[Preempt] 抢占请求 {victim.uid}，释放 {n_pages} 页"
            )

        return pages_freed

    def _try_resume_swapped(self) -> None:
        """
        尝试恢复一个之前被 swap out 的请求。

        当有 free_slots 空闲时自动调用。
        恢复的流程:
          1. 从 swapped_reqs 中取出一个请求
          2. 放回 decode_manager.running_reqs
          3. 下一次 _schedule_next_batch 会选中它
          4. _prepare_batch → ensure_pages_on_gpu() 自动从 CPU swap 恢复
        """
        if not self.swapped_reqs or len(self.cache_manager.free_slots) == 0:
            return

        # 随便选一个 swapped 请求恢复
        req = self.swapped_reqs.pop()
        self.decode_manager.running_reqs.add(req)
        logger.info_rank0(
            f"[Preempt] 恢复请求 {req.uid}，等待 restore..."
        )

    def _abort_swapped_req(self, uid: int) -> bool:
        """
        中止一个被 swap out 的请求。
        清理 CPU swap 里的数据和 table slot。

        Returns:
            True 如果找到了并中止了该请求
        """
        for req in self.swapped_reqs:
            if req.uid == uid:
                self.swapped_reqs.discard(req)
                # 清理该请求的 CPU swap 条目
                cpu_swap = self.cache_manager.cpu_swap
                if cpu_swap is not None:
                    row = self.engine.page_table[req.table_idx, :req.device_len]
                    for idx in row.tolist():
                        if idx >= 0 and cpu_swap.is_swapped(idx):
                            cpu_swap.unpin(idx)  # 允许 FIFO 覆盖
                self.table_manager.free(req.table_idx)
                logger.info_rank0(
                    f"[Preempt] 中止 swapped 请求 {uid}"
                )
                return True
        return False

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        batch, sample_args, input_mapping, output_mapping = forward_input
        batch.input_ids = self.token_pool[input_mapping]
        forward_output = self.engine.forward_batch(batch, sample_args)
        self.token_pool[output_mapping] = forward_output.next_tokens_gpu
        self.decode_manager.filter_reqs(forward_input.batch.reqs)
        return forward_output


def _make_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    needed_size = sum(r.extend_len for r in batch.padded_reqs)
    indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        torch.arange(
            req.cached_len,
            req.device_len,
            dtype=torch.int32,
            out=indices_host[offset : offset + length],
        )
        offset += length
    return indices_host.to(device, non_blocking=True)


def _make_input_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_host = torch.empty(len(batch.positions), dtype=torch.int64, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        mapping_host[offset : offset + length].fill_(req.table_idx)
        offset += length
    return mapping_host.to(device, non_blocking=True), batch.positions.to(torch.int64)


def _make_write_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_list = [req.table_idx for req in batch.reqs]
    mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)
    write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
    write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)
    return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)
