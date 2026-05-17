"""
Test CpuSwapManager evict/restore cycle.

Creates a small GPU KV cache, allocates a CPU swap buffer,
evicts GPU pages to CPU, restores them, and verifies data integrity.
"""

from __future__ import annotations

import torch
import pytest
from minisgl.kvcache.cpu_swap import CpuSwapManager


def _make_kv_cache(
    num_pages: int,
    num_layers: int,
    page_size: int,
    kv_heads: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
):
    """Create a minimal KV cache pool that mimics MHAKVCache.

    The real _kv_buffer in mha_pool.py has shape:
        [2, num_layers, num_pages, page_size, kv_heads, head_dim]

    The pool exposes:
      - _kv_buffer : same shape as MHAKVCache
      - k_cache(layer_id) -> slice for that layer K
      - v_cache(layer_id) -> slice for that layer V
      - num_layers, device
    """
    buf = torch.randn(2, num_layers, num_pages, page_size, kv_heads, head_dim,
                      dtype=dtype, device=device)

    NL = num_layers
    DEV = device

    class FakeKVCache:
        _kv_buffer = buf
        num_layers = NL
        device = DEV

        def k_cache(self, layer_id: int):
            return buf[0, layer_id]  # [num_pages, page_size, kv_heads, head_dim]

        def v_cache(self, layer_id: int):
            return buf[1, layer_id]

    return FakeKVCache()


class TestCpuSwapEvictRestore:
    """Verify CpuSwapManager evict → D2H → H2D → restore cycle."""

    NUM_PAGES = 16
    NUM_LAYERS = 4
    PAGE_SIZE = 1
    KV_HEADS = 8
    HEAD_DIM = 128
    SWAP_CAPACITY = 8

    @pytest.fixture(autouse=True)
    def setup(self):
        self.device = torch.device("cuda:0")
        self.kv_cache = _make_kv_cache(
            self.NUM_PAGES, self.NUM_LAYERS, self.PAGE_SIZE,
            self.KV_HEADS, self.HEAD_DIM, self.device,
        )
        from minisgl.kvcache.cpu_swap import CpuSwapManager
        self.swap = CpuSwapManager(
            capacity_pages=self.SWAP_CAPACITY,
            kv_cache=self.kv_cache,
            dtype=torch.float16,
            pin_memory=True,
        )

    def _gpu_page_data(self, page_idx: int) -> torch.Tensor:
        """Return a snapshot of all K/V data for a GPU page."""
        return self.kv_cache._kv_buffer[:, :, page_idx, :, :, :].clone().cpu()

    def test_evict_single_page(self):
        """Evict one page and verify it's in the swap map."""
        self.swap.evict(torch.tensor([0], device=self.device))
        assert self.swap.num_swapped == 1
        assert self.swap.is_swapped(0)
        assert not self.swap.is_swapped(1)

    def test_evict_restore_roundtrip(self):
        """Evict a page, restore it to a new GPU slot, and verify data matches."""
        gpu_data_before = self._gpu_page_data(5)

        # Evict page 5
        self.swap.evict(torch.tensor([5], device=self.device))
        torch.cuda.synchronize()

        # Restore to new GPU slot 10
        self.swap.restore([5], [10])
        torch.cuda.synchronize()

        # Verify data matches
        gpu_data_after = self._gpu_page_data(10)
        assert torch.equal(gpu_data_before, gpu_data_after), \
            "Data after restore does not match original"

        # Old page should no longer be tracked
        assert not self.swap.is_swapped(5)

    def test_multiple_evict_restore(self):
        """Evict multiple pages and restore them in a batch."""
        pages_to_evict = torch.tensor([0, 1, 2, 3], device=self.device)
        snapshots = [self._gpu_page_data(i) for i in range(4)]

        self.swap.evict(pages_to_evict)
        torch.cuda.synchronize()

        assert self.swap.num_swapped == 4

        # Restore to new slots 8,9,10,11
        new_slots = [8, 9, 10, 11]
        self.swap.restore([0, 1, 2, 3], new_slots)
        torch.cuda.synchronize()

        for i, new_slot in enumerate(new_slots):
            assert torch.equal(snapshots[i], self._gpu_page_data(new_slot)), \
                f"Page {i} data mismatch after restore"

    def test_fifo_eviction_from_swap(self):
        """When CPU swap buffer fills, oldest entry should be evicted (FIFO)."""
        # Fill swap buffer completely
        all_pages = torch.arange(self.SWAP_CAPACITY, device=self.device)
        self.swap.evict(all_pages)
        torch.cuda.synchronize()
        assert self.swap.num_swapped == self.SWAP_CAPACITY
        assert self.swap.is_full

        # Evict one more page — should evict oldest (page 0), add page 8
        self.swap.evict(torch.tensor([self.SWAP_CAPACITY], device=self.device))
        torch.cuda.synchronize()

        assert not self.swap.is_swapped(0), "Oldest page should be evicted from swap"
        assert self.swap.is_swapped(self.SWAP_CAPACITY), "New page should be in swap"
        assert self.swap.num_swapped == self.SWAP_CAPACITY  # capacity unchanged

    def test_restore_nonexistent_page(self):
        """Restoring a page not in swap map should be a no-op."""
        self.swap.restore([999], [0])  # should not raise
        torch.cuda.synchronize()  # should not crash

    def test_clear(self):
        """Clear should reset all state."""
        self.swap.evict(torch.tensor([1, 2, 3], device=self.device))
        torch.cuda.synchronize()
        assert self.swap.num_swapped == 3

        self.swap.clear()
        assert self.swap.num_swapped == 0
        assert not self.swap.is_swapped(1)

    def test_evict_empty_tensor(self):
        """Evicting an empty tensor is a no-op."""
        self.swap.evict(torch.tensor([], device=self.device, dtype=torch.int64))
        assert self.swap.num_swapped == 0

    def test_pin_protects_evicted_page(self):
        """Pinned page should NOT be FIFO-evicted from CPU swap."""
        # Fill swap buffer completely
        all_pages = torch.arange(self.SWAP_CAPACITY, device=self.device)
        self.swap.evict(all_pages)
        torch.cuda.synchronize()
        assert self.swap.num_swapped == self.SWAP_CAPACITY

        # Pin page 0
        self.swap.pin(0)

        # Try evicting page 10 (valid index, NUM_PAGES=16)
        self.swap.evict(torch.tensor([10], device=self.device))
        torch.cuda.synchronize()

        # Page 0 should still be in swap (pin protected it)
        assert self.swap.is_swapped(0), "Pinned page should survive FIFO eviction"

    def test_unpin_allows_eviction(self):
        """After unpin, the page can be FIFO-evicted."""
        all_pages = torch.arange(self.SWAP_CAPACITY, device=self.device)
        self.swap.evict(all_pages)
        torch.cuda.synchronize()

        # Pin then unpin page 0
        self.swap.pin(0)
        self.swap.unpin(0)

        # Evict one more — FIFO head (page 0) is now unpinned
        self.swap.evict(torch.tensor([10], device=self.device))
        torch.cuda.synchronize()

        assert not self.swap.is_swapped(0), "Unpinned page should be evictable"

    def test_pin_count_multi_restore_clears(self):
        """restore should clear pin_count."""
        self.swap.evict(torch.tensor([5], device=self.device))
        self.swap.pin(5)  # pin count = 1
        torch.cuda.synchronize()

        # Restore should clear pin_count
        self.swap.restore([5], [10])
        torch.cuda.synchronize()

        assert not self.swap.is_swapped(5)
        # Page 5 is no longer tracked, so its pin_count should be gone
        # Internally, _pin_count.pop was called inside restore

    def test_all_pinned_skip_evict(self):
        """When all entries are pinned, evict should be a no-op."""
        # Only 2 pages to make it easy
        small_swap = CpuSwapManager(
            capacity_pages=2,
            kv_cache=self.kv_cache,
            dtype=torch.float16,
            pin_memory=True,
        )
        small_swap.evict(torch.tensor([0, 1], device=self.device))
        small_swap.pin(0)
        small_swap.pin(1)

        # Both slots pinned — evict should skip (use valid index < 16)
        small_swap.evict(torch.tensor([10], device=self.device))
        torch.cuda.synchronize()

        assert small_swap.num_swapped == 2  # no new entry
        assert small_swap.is_swapped(0)
        assert small_swap.is_swapped(1)
        assert not small_swap.is_swapped(2)

    def test_pinned_page_skip_repeated_evict(self):
        """Evicting a pinned page index again should be a no-op (preserves swap_map entry)."""
        self.swap.evict(torch.tensor([5], device=self.device))
        self.swap.pin(5)
        torch.cuda.synchronize()

        # Try evicting page 5 again — should skip because it's pinned
        self.swap.evict(torch.tensor([5], device=self.device))
        torch.cuda.synchronize()

        # Page 5 should still be in swap with the original data
        assert self.swap.is_swapped(5)

        # Restore should still work with the original data
        self.swap.restore([5], [10])
        torch.cuda.synchronize()
        assert not self.swap.is_swapped(5)
