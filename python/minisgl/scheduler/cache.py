from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
from minisgl.core import Req
from minisgl.kvcache import BaseCacheHandle, MatchResult, create_prefix_cache
from minisgl.utils import div_ceil

if TYPE_CHECKING:
    from minisgl.kvcache.cpu_swap import CpuSwapManager
    from .utils import PendingReq


class CacheManager:
    def __init__(
        self,
        num_pages: int,
        page_size: int,
        page_table: torch.Tensor,
        type: str,
        cpu_swap: Optional[CpuSwapManager] = None,
        swap_out_cb=None,
    ):
        # The `_free_slots` follows a page-aligned manner. For example, if page_size = 2,
        # the `_free_slots` may look like [0, 2, 4, 6, ...], and each slot represents a page.
        device = page_table.device
        self.free_slots = torch.arange(num_pages, dtype=torch.int32, device=device) * page_size
        self.prefix_cache = create_prefix_cache(device=device, type=type)
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size
        self.cpu_swap = cpu_swap
        # swap_out_cb: callable(needed_pages) -> int
        # 当 _allocate 连 prefix_cache.evict 后都凑不够页时调用。
        # 回调应该 swap out 一些 decode 请求来释放 GPU 页，
        # 返回实际释放的页数。为 None 表示不支持抢占。
        self._swap_out_cb = swap_out_cb

    def match_req(self, req: PendingReq) -> MatchResult:
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        return self.prefix_cache.match_prefix(req.input_ids[: input_len - 1])

    @property
    def available_size(self) -> int:
        return self.prefix_cache.size_info.evictable_size + len(self.free_slots) * self.page_size

    def lock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=True)

    def allocate_paged(self, reqs: List[Req]) -> None:
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []
        for req in reqs:
            first_page = div_ceil(req.cached_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))
        if needed_pages > 0:
            allocated = self._page_to_token(self._allocate(needed_pages))
            _write_page_table(self.page_table, allocated, allocation_info, self.page_size)

    def ensure_pages_on_gpu(self, reqs: List[Req]) -> None:
        """Before forward pass, restore any swapped-out pages needed by *reqs*.

        This handles the case where a prefix cache hit returns page indices
        that have been evicted from GPU and swapped to CPU.
        """
        if self.cpu_swap is None or self.cpu_swap.num_swapped == 0:
            return

        # Collect all unique page indices referenced by the batch
        needed_gpu: set[int] = set()
        for req in reqs:
            indices = self.page_table[req.table_idx, : req.device_len]
            for idx in indices.tolist():
                if idx >= 0 and self.cpu_swap.is_swapped(idx):
                    needed_gpu.add(idx)

        if not needed_gpu:
            return

        # Allocate fresh GPU pages from the free pool
        needed_list = list(needed_gpu)
        fresh_pages = self._allocate(len(needed_list))

        # Restore KV data from CPU swap to the fresh GPU pages
        self.cpu_swap.restore(needed_list, fresh_pages)

        # Update page table: replace old (swapped) indices with fresh ones
        old_to_new = dict(zip(needed_list, fresh_pages.tolist()))
        for req in reqs:
            row = self.page_table[req.table_idx, : req.device_len]
            for pos in range(len(row)):
                old = int(row[pos].item())
                if old in old_to_new:
                    row[pos] = old_to_new[old]

    def cache_req(self, req: Req, *, finished: bool) -> None:
        # ==================================== valid cache region ====================================
        # [0, req.cached_len)                       This part is valid for attention kernel read/write.
        # [0, old_handle.cached_len)                This part is in the prefix cache before prefill.
        # [old_handle.cached_len, req.cached_len)   This part is allocated by cache manager for this request.
        # ================================== allocated cache region ==================================
        # [old_handle.cached_len, cached_len)       This part was not in the prefix cache when prefill,
        #                                           but later cached by other requests.
        #                                           We must free them to avoid memory leak.
        # [cached_len, new_handle.cached_len)       This part is newly inserted into the prefix cache.
        # [new_handle.cached_len, req.cached_len)   This part is tailing part that can not inserted into the prefix cache.
        #                                           We should free it if the request has finished.
        insert_ids = req.input_ids[: req.cached_len]
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        old_handle = req.cache_handle
        cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
        # unlock until all operations on handle is done
        self.unlock(old_handle)
        # this part is already in the prefix cache, free it
        self._free(page_indices[old_handle.cached_len : cached_len])
        if finished:  # this tail part should be freed
            self._free(page_indices[new_handle.cached_len :])
        else:  # keep the tail part, update the handle
            req.cache_handle = new_handle
            self.lock(new_handle)

    def check_integrity(self) -> None:
        self.prefix_cache.check_integrity()
        cache_pages = self.prefix_cache.size_info.total_size // self.page_size
        if len(self.free_slots) + cache_pages != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_pages({len(self.free_slots)}) +"
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )
        if self.page_size > 1:
            assert torch.all(self.free_slots % self.page_size == 0)

    @contextmanager
    def lazy_free_region(self):
        def lazy_free(indices: torch.Tensor) -> None:
            lazy_free_list.append(indices[:: self.page_size])

        lazy_free_list: List[torch.Tensor] = []
        try:
            self._free = lazy_free
            yield
        finally:
            del self._free
            self.free_slots = torch.cat([self.free_slots] + lazy_free_list)

    def _allocate(self, needed_pages: int) -> torch.Tensor:
        if needed_pages > (free_pages := len(self.free_slots)):
            # Step 1: 先尝试 prefix cache evict
            evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
            # CPU swap: 在回收 GPU 前保存被踢出页的数据
            if self.cpu_swap is not None and len(evicted) > 0:
                self.cpu_swap.evict(evicted)
            self.free_slots = torch.cat([self.free_slots, evicted[:: self.page_size]])

        if needed_pages > len(self.free_slots) and self._swap_out_cb is not None:
            # Step 2: prefix cache 不够 → 抢占正在 decode 的请求
            deficit = needed_pages - len(self.free_slots)
            freed = self._swap_out_cb(deficit)
            # 回调可能释放了被锁 prefix 节点的引用，重试 evict
            if freed > 0 and needed_pages > len(self.free_slots):
                still_short = needed_pages - len(self.free_slots)
                more_evicted = self.prefix_cache.evict(still_short * self.page_size)
                if self.cpu_swap is not None and len(more_evicted) > 0:
                    self.cpu_swap.evict(more_evicted)
                self.free_slots = torch.cat([self.free_slots, more_evicted[:: self.page_size]])

        assert len(self.free_slots) >= needed_pages, (
            f"Cannot allocate {needed_pages} pages even after swap-out."
        )
        allocated = self.free_slots[:needed_pages]
        self.free_slots = self.free_slots[needed_pages:]
        return allocated

    def _free(self, indices: torch.Tensor) -> None:
        if len(indices) > 0:
            self.free_slots = torch.cat([self.free_slots, indices[:: self.page_size]])

    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:
        if self.page_size == 1:
            return pages
        # [X * page_size] -> [X * page_size, ..., X * page_size + page_size - 1]
        offsets = torch.arange(self.page_size, device=self.device, dtype=torch.int32)
        return (pages.unsqueeze(1) + offsets).flatten()


def _write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    needed_tokens = len(allocated)
    table_idx_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    positions_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    offset = 0
    for table_idx, first_page, last_page in allocation_info:
        first_pos, last_pos = first_page * page_size, last_page * page_size
        length = last_pos - first_pos
        table_idx_host[offset : offset + length].fill_(table_idx)
        torch.arange(first_pos, last_pos, out=positions_host[offset : offset + length])
        offset += length
    assert offset == needed_tokens, "Mismatch in allocated tokens and filled tokens."
    table_idxs = table_idx_host.to(page_table.device, non_blocking=True)
    offsets = positions_host.to(page_table.device, non_blocking=True)
    page_table[table_idxs, offsets] = allocated
