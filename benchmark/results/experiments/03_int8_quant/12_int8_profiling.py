"""
12 — INT8 微基准分析脚本

用途: 精确测量 INT8 dequant + GEMM 的瓶颈分解, 对比 FP16 vs INT8 vs Fused
方法: torch.cuda.Event 精确计时, 模拟 decode(M=1) / prefill(M=1024) 场景

用法:
  # FP16 baseline
  python 12_int8_profiling.py

  # INT8 当前实现 (dequant + GEMM 分开)
  python 12_int8_profiling.py --int8

  # INT8 fused kernel (如果已实现)
  python 12_int8_profiling.py --fused

  # 全部对比, 输出表格
  python 12_int8_profiling.py --all
"""

import argparse
import csv
import os
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Optional

import torch
import torch.nn.functional as F

DTYPE = torch.float16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── 测试配置 ──────────────────────────────────────────────────
# Llama-3-8B 典型线性层尺寸, 覆盖 QKV/O/gate/up/down
TEST_CASES = [
    # M=1 (decode 模拟: 1 token)
    {"label": "decode_QKV",   "M": 1, "K": 4096, "N": 4096},
    {"label": "decode_gate",  "M": 1, "K": 4096, "N": 14336},
    {"label": "decode_up",    "M": 1, "K": 4096, "N": 14336},
    {"label": "decode_down",  "M": 1, "K": 14336, "N": 4096},
    {"label": "decode_O",     "M": 1, "K": 4096, "N": 4096},
    # M=1024 (prefill 模拟: 1024 tokens)
    {"label": "prefill_QKV",  "M": 1024, "K": 4096, "N": 4096},
    {"label": "prefill_gate", "M": 1024, "K": 4096, "N": 14336},
    {"label": "prefill_up",   "M": 1024, "K": 4096, "N": 14336},
    {"label": "prefill_down", "M": 1024, "K": 14336, "N": 4096},
    {"label": "prefill_O",    "M": 1024, "K": 4096, "N": 4096},
]

NUM_WARMUP = 10
NUM_REPEAT = 50


# ── 结果数据结构 ──────────────────────────────────────────────
@dataclass
class BenchResult:
    path: str          # "FP16", "INT8", "FUSED"
    label: str         # test case name
    M: int
    K: int
    N: int
    dequant_ms: float  # dequant 耗时 (ms), FP16 时为 0
    gemm_ms: float     # GEMM 耗时 (ms)
    total_ms: float    # 总耗时 (ms)
    # 带宽估算 (GB)
    hbm_read_int8_gb: float
    hbm_read_fp16_gb: float
    hbm_write_gb: float


# ── 三种前向路径 ──────────────────────────────────────────────

def forward_fp16(x: torch.Tensor, w_fp16: torch.Tensor,
                 bias: Optional[torch.Tensor]) -> torch.Tensor:
    """FP16 baseline: 直接 GEMM"""
    return F.linear(x, w_fp16, bias)


def forward_int8_dequant(x: torch.Tensor, w_int8: torch.Tensor,
                         scale: torch.Tensor,
                         bias: Optional[torch.Tensor]) -> torch.Tensor:
    """当前 INT8 实现: dequant → GEMM (两层 kernel)"""
    w_fp16 = w_int8.to(DTYPE, non_blocking=True) * scale
    return F.linear(x, w_fp16, bias)


def forward_fused(x: torch.Tensor, w_int8: torch.Tensor,
                  scale: torch.Tensor,
                  bias: Optional[torch.Tensor]) -> torch.Tensor:
    """INT8 fused kernel: dequant + GEMM 融合 (单 kernel, 不写 HBM)"""
    from minisgl.kernel.triton.w8a16_fused_gemm import w8a16_linear

    return w8a16_linear(x, w_int8, scale, bias)


# ── 微基准计时器 ──────────────────────────────────────────────

def measure_path(path_name: str, fn, warmup: int,
                 repeat: int) -> dict:
    """用 torch.cuda.Event 测量 GPU 耗时"""
    # warmup
    for _ in range(warmup):
        fn()

    # 如果要分解 dequant 和 GEMM, 分别计时
    # 这里总计时就是 fn 的整体时间
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    times = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        start_event.record()
        fn()
        end_event.record()
        torch.cuda.synchronize()
        times.append(start_event.elapsed_time(end_event))

    times.sort()
    # 取中位数 (去掉噪音)
    median_ms = times[len(times) // 2]
    p90_ms = times[int(len(times) * 0.9)]
    return {
        "median_ms": median_ms,
        "p90_ms": p90_ms,
        "min_ms": min(times),
        "max_ms": max(times),
    }


def run_single_case(path: str, M: int, K: int, N: int,
                    use_int8: bool, use_fused: bool,
                    warmup: int, repeat: int) -> BenchResult:
    """对单个 (M, K, N) 配置运行测试"""
    # 创建输入张量
    x = torch.randn(M, K, dtype=DTYPE, device=DEVICE)

    # 创建权重
    if use_int8:
        # INT8 权重 + scale
        w_int8 = torch.randint(-127, 127, (N, K), dtype=torch.int8, device=DEVICE)
        scale = torch.randn(N, 1, dtype=DTYPE, device=DEVICE).abs() + 0.001
        w_fp16 = None
    else:
        w_fp16 = torch.randn(N, K, dtype=DTYPE, device=DEVICE)
        w_int8 = None
        scale = None

    bias = None

    # 计时函数
    if use_fused:
        def fn():
            return forward_fused(x, w_int8, scale, bias)
        path_name = "FUSED"
    elif use_int8:
        def fn():
            return forward_int8_dequant(x, w_int8, scale, bias)
        path_name = "INT8"
    else:
        def fn():
            return forward_fp16(x, w_fp16, bias)
        path_name = "FP16"

    # 分别计时 dequant 和 GEMM (仅 INT8 模式)
    dequant_ms = 0.0
    gemm_ms = 0.0

    if use_int8 and not use_fused:
        # 单独测 dequant
        def dequant_only():
            w_int8.to(DTYPE, non_blocking=True) * scale
        d = measure_path("dequant", dequant_only, warmup, repeat)
        dequant_ms = d["median_ms"]

        # 单独测 GEMM (预 dequant 后)
        w_fp16_tmp = w_int8.to(DTYPE, non_blocking=True) * scale
        torch.cuda.synchronize()

        def gemm_only():
            F.linear(x, w_fp16_tmp, bias)
        g = measure_path("gemm", gemm_only, warmup, repeat)
        gemm_ms = g["median_ms"]

    # 总计时
    total = measure_path(path_name, fn, warmup, repeat)
    total_ms = total["median_ms"]

    # 带宽估算
    bytes_int8 = M * K * 1 + N * K * 1 if use_int8 else 0  # INT8 读
    bytes_fp16 = M * K * 2 + N * K * 2                      # FP16 读 (x + w)
    bytes_write = M * N * 2                                  # FP16 输出

    return BenchResult(
        path=path_name,
        label=f"{'decode' if M == 1 else 'prefill'}_M{M}_K{K}_N{N}",
        M=M, K=K, N=N,
        dequant_ms=dequant_ms,
        gemm_ms=gemm_ms,
        total_ms=total_ms,
        hbm_read_int8_gb=bytes_int8 / (1 << 30),
        hbm_read_fp16_gb=bytes_fp16 / (1 << 30),
        hbm_write_gb=bytes_write / (1 << 30),
    )


# ── 主流程 ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="INT8 微基准分析")
    parser.add_argument("--int8", action="store_true", help="测 INT8 当前实现")
    parser.add_argument("--fused", action="store_true", help="测 INT8 fused kernel")
    parser.add_argument("--all", action="store_true", help="全部对比")
    parser.add_argument("--warmup", type=int, default=NUM_WARMUP)
    parser.add_argument("--repeat", type=int, default=NUM_REPEAT)
    args = parser.parse_args()

    # 确定要跑的 path
    paths_to_run = []
    if args.all:
        paths_to_run = [("FP16", False, False),
                        ("INT8", True, False)]
        if args.fused:
            paths_to_run.append(("FUSED", True, True))
    elif args.fused:
        paths_to_run = [("FUSED", True, True)]
    elif args.int8:
        paths_to_run = [("INT8", True, False)]
    else:
        paths_to_run = [("FP16", False, False)]

    # 输出
    output_dir = os.path.dirname(os.path.abspath(__file__))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"12_int8_profiling_{timestamp}.csv")

    fieldnames = list(BenchResult.__annotations__.keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

    print("=" * 100)
    print("12 — INT8 微基准分析")
    print(f"设备: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
    print(f"路径: {[p[0] for p in paths_to_run]}")
    print(f"Warmup: {args.warmup}, Repeat: {args.repeat}")
    print("=" * 100)

    all_results = []
    for path_name, use_int8, use_fused in paths_to_run:
        print(f"\n{'─' * 80}")
        print(f"  路径: {path_name}")
        print(f"{'─' * 80}")

        for tc in TEST_CASES:
            M, K, N = tc["M"], tc["K"], tc["N"]
            label = tc["label"]

            print(f"  [{label}] M={M:>4}, K={K:>5}, N={N:>5}  ...", end=" ", flush=True)

            try:
                r = run_single_case(path_name, M, K, N,
                                    use_int8, use_fused,
                                    args.warmup, args.repeat)

                # 带宽利用率估算
                total_bytes = r.hbm_read_int8_gb + r.hbm_read_fp16_gb + r.hbm_write_gb
                bw_util = (total_bytes / (r.total_ms / 1000)) / 696 * 100 if r.total_ms > 0 else 0

                print(f"total={r.total_ms:.3f}ms "
                      f"dequant={r.dequant_ms:.3f}ms "
                      f"gemm={r.gemm_ms:.3f}ms "
                      f"rd={total_bytes:.2f}GB "
                      f"bw={bw_util:.0f}%")

                all_results.append(r)
                with open(csv_path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writerow(asdict(r))

            except Exception as e:
                print(f"FAILED: {e}")
                import traceback
                traceback.print_exc()

    # 汇总表
    if len(paths_to_run) > 1:
        print("\n\n" + "=" * 100)
        print("  汇总对比")
        print("=" * 100)

        # 按 label 分组
        from collections import defaultdict
        by_label = defaultdict(list)
        for r in all_results:
            by_label[r.label].append(r)

        for label, results in sorted(by_label.items()):
            if len(results) < 2:
                continue
            fp16_r = next((r for r in results if r.path == "FP16"), None)
            int8_r = next((r for r in results if r.path == "INT8"), None)
            fused_r = next((r for r in results if r.path == "FUSED"), None)

            if fp16_r and int8_r:
                slowdown = int8_r.total_ms / fp16_r.total_ms if fp16_r.total_ms > 0 else float('inf')
                dequant_pct = (int8_r.dequant_ms / int8_r.total_ms * 100) if int8_r.total_ms > 0 else 0
                gemm_pct = (int8_r.gemm_ms / int8_r.total_ms * 100) if int8_r.total_ms > 0 else 0

                print(f"\n  [{label}]")
                print(f"    FP16:        {fp16_r.total_ms:>8.3f} ms")
                print(f"    INT8:        {int8_r.total_ms:>8.3f} ms  ({slowdown:.1f}x 慢于 FP16)")
                print(f"      其中 dequant: {int8_r.dequant_ms:>8.3f} ms ({dequant_pct:.0f}%)")
                print(f"            GEMM: {int8_r.gemm_ms:>8.3f} ms ({gemm_pct:.0f}%)")
                if fused_r:
                    fused_speedup = int8_r.total_ms / fused_r.total_ms if fused_r.total_ms > 0 else 0
                    print(f"    FUSED:       {fused_r.total_ms:>8.3f} ms ({fused_speedup:.1f}x 快于 INT8)")

    print(f"\nCSV: {csv_path}")
    print("=== 完成 ===")


if __name__ == "__main__":
    main()