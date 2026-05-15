"""
11 — INT8 量化对比实验脚本

用途: 对比 Llama-3-8B FP16 vs INT8 的性能差异
背景: FP16 权重 16GB, INT8 后 ~8GB, 省出 8GB 给 KV cache
      预期 BS 上限从 64 推到 128, 但 dequant 开销可能拖慢单步速度
用法:
  FP16: CUDA_VISIBLE_DEVICES=1 python 11_int8_bench.py
  INT8: CUDA_VISIBLE_DEVICES=1 python 11_int8_bench.py --int8

输出: CSV + 终端摘要 + 显存分配日志
"""

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from random import randint, seed

import torch

from minisgl.core import SamplingParams
from minisgl.llm import LLM


# ── 配置 ──────────────────────────────────────────────────────
MODEL_PATH = "/home/ltf/.cache/modelscope/hub/LLM-Research/Meta-Llama-3-8B"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64]
INPUT_LENGTHS = [128, 512, 1024]
OUTPUT_LENGTH = 128
MAX_SEQ_LEN = 2048
NUM_REPEAT = 3

# INT8 模式下额外测试 BS=128 (预期省出显存后能跑)
INT8_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64]


# ── GPU 监控 ──────────────────────────────────────────────────
@dataclass
class GpuSnapshot:
    util: float
    mem_used: float
    mem_total: float
    temp: float
    power: float


def gpu_snapshot(gpu_index=0) -> GpuSnapshot:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
                "-i", str(gpu_index),
            ],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        parts = [x.strip() for x in out.split(", ")]
        return GpuSnapshot(
            util=float(parts[0]),
            mem_used=float(parts[1]),
            mem_total=float(parts[2]),
            temp=float(parts[3]),
            power=float(parts[4]),
        )
    except Exception:
        return GpuSnapshot(0, 0, 0, 0, 0)


def get_gpu_memory(device="cuda:0") -> tuple:
    """Return (free, total) in GiB. Uses nvidia-smi to avoid CUDA init."""
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        parts = [x.strip() for x in out.split(", ")]
        free_mib = float(parts[0])
        total_mib = float(parts[1])
        return free_mib / 1024, total_mib / 1024
    except Exception:
        return 0, 0


# ── 数据 ──────────────────────────────────────────────────────
@dataclass
class BenchResult:
    mode: str  # "FP16" or "INT8"
    batch_size: int
    input_len: int
    output_len: int
    ttft_ms: float
    total_time_s: float
    throughput_tok_s: float
    tokens_per_seq: float
    gpu_util_avg: float
    gpu_mem_used: float
    gpu_temp_max: float


def make_prompts(batch_size, input_len, output_len, seed_val=42):
    seed(seed_val)
    prompt_ids = [
        [randint(0, 10000) for _ in range(input_len)]
        for _ in range(batch_size)
    ]
    sampling_params = [
        SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=output_len)
        for _ in range(batch_size)
    ]
    return prompt_ids, sampling_params


def run_single_test(llm, batch_size, input_len, output_len, mode) -> BenchResult:
    prompt_ids, sampling_params = make_prompts(batch_size, input_len, output_len)

    # warmup (小 BS 跳过, 因为 main 里已经做了全局 warmup)
    if batch_size > 1:
        ws_ids = [prompt_ids[0][:64]]
        ws_sp = SamplingParams(temperature=0.1, max_tokens=8)
        llm.generate(ws_ids, ws_sp)

    # TTFT (max_tokens=1)
    ttft_sp = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=1)
    torch.cuda.synchronize()
    t0 = time.time()
    llm.generate(prompt_ids, [ttft_sp] * batch_size)
    torch.cuda.synchronize()
    ttft_s = (time.time() - t0) / batch_size

    # 吞吐量
    torch.cuda.synchronize()
    t0 = time.time()
    results = llm.generate(prompt_ids, sampling_params)
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    actual_tokens = sum(len(r["token_ids"]) for r in results)
    throughput = actual_tokens / elapsed if elapsed > 0 else 0

    snap = gpu_snapshot()

    return BenchResult(
        mode=mode,
        batch_size=batch_size,
        input_len=input_len,
        output_len=output_len,
        ttft_ms=ttft_s * 1000,
        total_time_s=elapsed,
        throughput_tok_s=throughput,
        tokens_per_seq=actual_tokens / batch_size,
        gpu_util_avg=snap.util,
        gpu_mem_used=snap.mem_used,
        gpu_temp_max=snap.temp,
    )


# ── 主流程 ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="INT8 vs FP16 Benchmark")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 quantization")
    args = parser.parse_args()
    enable_int8 = args.int8
    mode = "INT8" if enable_int8 else "FP16"

    # 选择 batch sizes (INT8 多跑 BS=128)
    batch_sizes = INT8_BATCH_SIZES if enable_int8 else BATCH_SIZES

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cuda_dev = os.environ.get("CUDA_VISIBLE_DEVICES", "not set")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(OUTPUT_DIR, f"11_int8_bench_{mode}_{timestamp}.csv")

    print("=" * 70)
    print(f"11 — INT8 量化对比实验 ({mode})")
    print(f"时间:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"模型:       {MODEL_PATH}")
    print(f"模式:       {mode}")
    print(f"CUDA_VISIBLE_DEVICES: {cuda_dev}")
    free_before, total = get_gpu_memory()
    print(f"GPU 显存:   空闲 {free_before:.1f} / {total:.1f} GiB")
    print(f"PyTorch:    {torch.__version__}, CUDA: {torch.version.cuda}")
    print(f"BS 范围:    {batch_sizes}")
    print(f"IN 范围:    {INPUT_LENGTHS}, OUT={OUTPUT_LENGTH}")
    print("=" * 70)

    # 加载模型
    print(f"\n加载模型 ({mode})...", flush=True)
    llm = LLM(
        MODEL_PATH,
        max_seq_len_override=MAX_SEQ_LEN,
        cuda_graph_max_bs=32,
        page_size=256,
        enable_int8=enable_int8,
    )

    free_after, _ = get_gpu_memory()
    model_mem = free_before - free_after
    print(f"模型加载后显存使用: {model_mem:.1f} GiB", flush=True)
    print(f"         剩余空闲: {free_after:.1f} GiB", flush=True)

    # Warmup
    print("Warmup...", flush=True)
    for bs in [1, 8, 64]:
        ids, sps = make_prompts(bs, 64, 8)
        llm.generate(ids, sps)
    print("Warmup 完成\n", flush=True)

    # CSV header
    fieldnames = list(BenchResult.__annotations__.keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

    # 测试循环
    all_results = []
    total_tests = len(batch_sizes) * len(INPUT_LENGTHS)
    idx = 0

    for bs in batch_sizes:
        for in_len in INPUT_LENGTHS:
            idx += 1
            print(f"[{idx}/{total_tests}] BS={bs}, IN={in_len}, OUT={OUTPUT_LENGTH}")

            best = None
            for rep in range(NUM_REPEAT):
                print(f"  repeat {rep+1}/{NUM_REPEAT}...", end=" ", flush=True)
                try:
                    r = run_single_test(llm, bs, in_len, OUTPUT_LENGTH, mode)
                    print(f"吞吐={r.throughput_tok_s:.1f} tok/s, TTFT={r.ttft_ms:.1f}ms, 耗时={r.total_time_s:.2f}s")
                    if best is None or r.throughput_tok_s > best.throughput_tok_s:
                        best = r
                except Exception as e:
                    print(f"FAILED: {e}")

            if best is not None:
                all_results.append(best)
                with open(csv_path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writerow(asdict(best))

    # 摘要
    print("\n" + "=" * 70)
    print(f"{mode} Llama-3-8B Benchmark 结果")
    print(f"显存用量: 加载后 {model_mem:.1f} GiB, 剩余 {free_after:.1f} GiB")
    print("=" * 70)
    print(f"{'BS':>4} {'IN':>5} {'OUT':>5} {'吞吐(tok/s)':>12} {'TTFT(ms)':>10} {'GPU%':>6}")
    print("-" * 50)
    for r in all_results:
        print(f"{r.batch_size:>4} {r.input_len:>5} {r.output_len:>5} {r.throughput_tok_s:>12.1f} {r.ttft_ms:>10.2f} {r.gpu_util_avg:>6.1f}")

    print(f"\nCSV: {csv_path}")
    print("=== 完成 ===")


if __name__ == "__main__":
    import subprocess  # for gpu_snapshot
    main()