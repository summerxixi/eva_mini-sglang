from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List

import torch

if TYPE_CHECKING:
    from .base import BaseKVCachePool


class CpuSwapManager:
    """
    CPU-side swap space for KV cache pages.

    作用:
      当 GPU 页不够用时，把一些页 D2H 复制到 CPU 暂存。
      以后需要时再 H2D 复制回 GPU。

    两种使用方式:
      1. 从 prefix_cache.evict() 路径: 保存被踢出的共享前缀页
      2. 从抢占路径 (swap_out): 保存正在 decode 的请求的页

    Layout:
      CPU buffer shape:
        [num_swap_pages, 2, num_layers, page_size, num_kv_heads, head_dim]

    数据流:
      evict():  _kv_buffer[:,:,page_idx]  →  CPU buffer
      restore(): CPU buffer  →  _kv_buffer[:,:,new_page_idx]

    Pin 机制:
      evict 时默认 pin_count = 1
      pin_count > 0 的条目不会被 FIFO 覆盖
      restore 或 clear 时自动清除 pin_count
    """

    def __init__(
        self,
        capacity_pages: int,
        kv_cache: BaseKVCachePool,
        dtype: torch.dtype,
        pin_memory: bool = True,
    ):
        self.capacity = capacity_pages
        self.device = kv_cache.device

        # 从 GPU KV cache 推断每页的形状
        k0 = kv_cache.k_cache(0)  # [num_pages, page_size, kv_heads, head_dim]
        *_, page_size, kv_heads, head_dim = k0.shape
        num_layers = kv_cache.num_layers

        # CPU 缓冲区，存放 GPU 页的副本
        self._cpu_buffer = torch.empty(
            capacity_pages,
            2,    # K + V
            num_layers,
            page_size,
            kv_heads,
            head_dim,
            dtype=dtype,
            pin_memory=pin_memory,
        )
        self._kv_cache = kv_cache
        self._num_layers = num_layers

        # 簿记: ring buffer + FIFO + pin
        self._cursor: int = 0          # ring buffer 写入位置（只在 count<capacity 时用）
        self._count: int = 0            # 已使用的条目数
        self._swap_map: Dict[int, int] = {}   # gpu_page_idx → cpu_slot_idx
        self._fifo: List[int] = []             # 先进先出顺序 (存 gpu_page_idx)
        self._pin_count: Dict[int, int] = {}   # gpu_page_idx → pin 计数
                                               # > 0: 不能被 FIFO 覆盖

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def num_swapped(self) -> int:
        return self._count

    @property
    def is_full(self) -> bool:
        return self._count >= self.capacity

    def evict(self, gpu_page_indices: torch.Tensor) -> None:
        """
        把 GPU 页的数据复制到 CPU swap buffer。

        数据流: _kv_buffer[:,:,page_idx]  →  cpu_buffer[slot]

        如果 buffer 已满，会按 FIFO 顺序找到第一个 pin_count==0 的条目覆盖。
        如果所有条目都被 pin 住了，跳过本次 evict（数据丢失但不会崩溃）。

        Args:
            gpu_page_indices: GPU 页号列表 (torch.Tensor, 可在 GPU 上)
        """
        n = len(gpu_page_indices)
        if n == 0:
            return

        # 把 GPU tensor 转为 Python list
        indices_np = gpu_page_indices.tolist() if gpu_page_indices.is_cuda else gpu_page_indices

        for gpu_idx in indices_np:
            # 如果这个 gpu_idx 已经被 pin 住了（在 swap_map 里有人依赖），
            # 不能再 evict 新的副本进来，否则会覆盖 swap_map 里的条目。
            if self._pin_count.get(gpu_idx, 0) > 0:
                continue

            if self._count < self.capacity:
                # buffer 还没满 → 直接用 cursor 位置
                cpu_slot = self._cursor
                self._count += 1
                self._cursor = (self._cursor + 1) % self.capacity
            else:
                # buffer 满了 → 找 FIFO 中第一个 pin_count==0 的条目覆盖
                cpu_slot = None
                for fifo_pos, old_gpu in enumerate(self._fifo):
                    if self._pin_count.get(old_gpu, 0) == 0:
                        # 找到可覆盖的条目
                        cpu_slot = self._swap_map.pop(old_gpu, None)
                        self._fifo.pop(fifo_pos)
                        self._pin_count.pop(old_gpu, None)
                        break
                if cpu_slot is None:
                    # 所有条目都被 pin 住了，跳过本次 evict
                    continue

            # D2H 复制: GPU _kv_buffer → CPU buffer
            # _kv_buffer[:,:,gpu_idx] 是第 gpu_idx 页的全部 KV 数据
            self._cpu_buffer[cpu_slot].copy_(
                self._kv_cache._kv_buffer[:, :, gpu_idx, :, :, :],
                non_blocking=True,
            )

            # 更新簿记
            self._swap_map[gpu_idx] = cpu_slot
            self._fifo.append(gpu_idx)
            # 注意: evict 本身不设 pin_count。
            # pin 是由外部调用者主动调用的（例如抢占时），
            # 这样 prefix_cache.evict() 路径不会误 pin 不需要保护的页。

    def restore(
        self, old_gpu_indices: List[int], new_gpu_indices: List[int]
    ) -> None:
        """
        把之前 evict 到 CPU swap 的页恢复回 GPU。

        数据流: cpu_buffer[slot]  →  _kv_buffer[:,:,new_gpu_idx]

        参数:
            old_gpu_indices: 当初 evict 时的 GPU 页号（作为 swap_map 的 key）
            new_gpu_indices: 新的 GPU 页号（数据恢复到这些页）
            两列表长度必须相同，对应位置一一配对。

        注意: restore 完成后自动清除 pin_count
        """
        assert len(old_gpu_indices) == len(new_gpu_indices)
        for old_gpu, new_gpu in zip(old_gpu_indices, new_gpu_indices):
            cpu_slot = self._swap_map.pop(old_gpu, None)
            if cpu_slot is None:
                continue
            # H2D 复制: CPU buffer → GPU _kv_buffer
            self._kv_cache._kv_buffer[:, :, new_gpu, :, :, :].copy_(
                self._cpu_buffer[cpu_slot],
                non_blocking=True,
            )
            # 从 FIFO 中移除
            self._fifo.remove(old_gpu)
            # 清除 pin_count (数据已安全取回)
            self._pin_count.pop(old_gpu, None)

    def is_swapped(self, gpu_page_idx: int) -> bool:
        """检查某页是否在 CPU swap 里。"""
        return gpu_page_idx in self._swap_map

    def pin(self, gpu_page_idx: int) -> None:
        """给某页增加一个 pin 计数，防止被 FIFO 覆盖。"""
        self._pin_count[gpu_page_idx] = self._pin_count.get(gpu_page_idx, 0) + 1

    def unpin(self, gpu_page_idx: int) -> None:
        """
        减少某页的 pin 计数。
        如果 pin_count 降到 0，该页可以被 FIFO 覆盖。
        """
        if gpu_page_idx in self._pin_count:
            self._pin_count[gpu_page_idx] -= 1
            if self._pin_count[gpu_page_idx] <= 0:
                del self._pin_count[gpu_page_idx]

    def clear(self) -> None:
        """清空所有状态。"""
        self._swap_map.clear()
        self._fifo.clear()
        self._cursor = 0
        self._count = 0
        self._pin_count.clear()

    def __repr__(self) -> str:
        pinned = sum(1 for v in self._pin_count.values() if v > 0)
        return (
            f"CpuSwapManager(capacity={self.capacity}, "
            f"used={self._count}/{self.capacity}, "
            f"pinned={pinned})"
        )
