"""
W8A16 Fused Dequant + GEMM Kernel (Triton)

目的:
  将 INT8 权重的反量化 (dequant) 与 FP16 矩阵乘法融合为一个 kernel。
  反量化在寄存器完成，不创建临时 FP16 张量，不额外读写 HBM。

对比当前实现:
  当前: INT8(HBM) → [dequant kernel] → FP16(HBM) → [GEMM kernel] → FP16(HBM)
        权重读两次: INT8 读 + FP16 再读
  Fused: INT8(HBM) → [dequant + GEMM fused] → FP16(HBM)
        权重读一次: INT8 读, 寄存器内转 FP16, 直接 GEMM

CUDA Graph 兼容:
  无显存分配 (no .to() / no cudaMalloc), 可被 torch.cuda.graph() 捕获。

用法:
  from minisgl.kernel.triton.w8a16_fused_gemm import w8a16_gemm
  y = w8a16_gemm(x, w_int8, scale)  # x: [M, K] fp16, w: [N, K] int8, scale: [N, 1] fp16
"""

import torch
import triton
import triton.language as tl


# ── W8A16 Fused GEMM (M>=1, 通用) ─────────────────────────────

@triton.autotune(
    configs=[
        # decode 场景 (小 M): 减小 BLOCK_M, 增大 BLOCK_N
        triton.Config({"BLOCK_M": 1, "BLOCK_N": 64,  "BLOCK_K": 64,  "GROUP_M": 1}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 1, "BLOCK_N": 128, "BLOCK_K": 64,  "GROUP_M": 1}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 1, "BLOCK_N": 256, "BLOCK_K": 64,  "GROUP_M": 1}, num_stages=4, num_warps=4),
        # prefill 场景 (大 M): 增大 BLOCK_M
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64,  "BLOCK_K": 64,  "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64,  "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64,  "BLOCK_K": 64,  "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64,  "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def w8a16_gemm_kernel(
    # 指针
    x_ptr, w_int8_ptr, scale_ptr, y_ptr,
    # 步长
    stride_x_m, stride_x_k,
    stride_w_n, stride_w_k,
    stride_y_m, stride_y_n,
    # 形状
    M, N, K,
    # 元参数 (由 autotune 填充)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """W8A16 fused dequant + GEMM kernel.

    每个 program 计算输出的一块 [BLOCK_M, BLOCK_N]。
    K 维按 BLOCK_K 分块循环。
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ── 初始化指针偏移 ──
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # x: [M, K], 步长 stride_x_m (行), stride_x_k (列)
    # w: [N, K], 步长 stride_w_n (行), stride_w_k (列)
    x_ptrs = x_ptr + offs_m[:, None] * stride_x_m + offs_k[None, :] * stride_x_k
    w_ptrs = w_int8_ptr + offs_n[:, None] * stride_w_n + offs_k[None, :] * stride_w_k

    # 累加器 (FP32 精度)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # ── K 维 tile 循环 ──
    for k in range(0, K, BLOCK_K):
        # 边界掩码 (防止越界)
        k_mask = offs_k[None, :] < K - k
        m_mask = offs_m[:, None] < M

        # 1. 加载 INT8 权重 tile [BLOCK_N, BLOCK_K]
        w_int8 = tl.load(w_ptrs, mask=k_mask, other=0)

        # 2. 反量化: INT8 → FP16 × scale (在寄存器完成!)
        #    scale 是 per-channel: [N, 1], 对 N 维广播
        s = tl.load(scale_ptr + offs_n)            # [BLOCK_N]
        w_fp16 = w_int8.to(tl.float16) * s[:, None]  # [BLOCK_N, BLOCK_K]

        # 3. 加载 FP16 激活 tile [BLOCK_M, BLOCK_K]
        x_fp16 = tl.load(x_ptrs, mask=m_mask & k_mask, other=0)

        # 4. GEMM 累加: x @ w^T 相当于 x @ w^T
        #    x: [BLOCK_M, BLOCK_K], w: [BLOCK_N, BLOCK_K]
        #    tl.dot(x, w.T) → [BLOCK_M, BLOCK_N]
        acc = tl.dot(x_fp16, w_fp16.T) + acc

        # 推进指针
        x_ptrs += BLOCK_K * stride_x_k
        w_ptrs += BLOCK_K * stride_w_k

    # ── 写回 HBM ──
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    y_ptrs = y_ptr + offs_m[:, None] * stride_y_m + offs_n[None, :] * stride_y_n
    m_mask = offs_m[:, None] < M
    n_mask = offs_n[None, :] < N
    tl.store(y_ptrs, acc.to(tl.float16), mask=m_mask & n_mask)


# ── Python 入口 ───────────────────────────────────────────────

def w8a16_gemm(x: torch.Tensor, w_int8: torch.Tensor,
               scale: torch.Tensor) -> torch.Tensor:
    """W8A16 fused dequant + GEMM.

    Args:
        x:      [M, K] FP16 激活
        w_int8: [N, K] INT8 权重 (per-channel 对称量化)
        scale:  [N, 1] FP16 per-channel 缩放因子

    Returns:
        y:      [M, N] FP16 输出
    """
    assert x.dtype == torch.float16, f"x must be fp16, got {x.dtype}"
    assert w_int8.dtype == torch.int8, f"w_int8 must be int8, got {w_int8.dtype}"
    assert scale.dtype == torch.float16, f"scale must be fp16, got {scale.dtype}"
    assert x.is_cuda and w_int8.is_cuda and scale.is_cuda, "All tensors must be on CUDA"
    assert x.shape[1] == w_int8.shape[1], f"K dim mismatch: x={x.shape[1]}, w={w_int8.shape[1]}"
    assert w_int8.shape[0] == scale.shape[0], f"N dim mismatch: w={w_int8.shape[0]}, scale={scale.shape[0]}"

    M, K = x.shape
    N = w_int8.shape[0]

    # 确保 scale 是 1D (如果是 [N, 1] → 压成 [N])
    if scale.dim() == 2 and scale.shape[1] == 1:
        scale = scale.squeeze(1)

    y = torch.empty(M, N, dtype=torch.float16, device=x.device)

    def grid(META):
        return (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)

    w8a16_gemm_kernel[grid](
        x, w_int8, scale, y,
        x.stride(0), x.stride(1),        # stride_x_m, stride_x_k
        w_int8.stride(0), w_int8.stride(1),  # stride_w_n, stride_w_k
        y.stride(0), y.stride(1),        # stride_y_m, stride_y_n
        M, N, K,
    )

    return y


# ── 快捷函数: 对 bias 的处理 ────────────────────────────────────

def w8a16_linear(x: torch.Tensor, w_int8: torch.Tensor,
                 scale: torch.Tensor,
                 bias: torch.Tensor | None = None) -> torch.Tensor:
    """W8A16 fused dequant + GEMM + bias (可选).

    用法与 F.linear(x, w, bias) 一致, 但 w 是 INT8 + scale。
    """
    y = w8a16_gemm(x, w_int8, scale)
    if bias is not None:
        y = y + bias
    return y


# ── 正确性测试 ─────────────────────────────────────────────────

def _test_correctness():
    """验证 fused kernel 输出 vs FP16 F.linear 和 dequant+F.linear 一致。"""
    torch.manual_seed(42)
    for M, K, N in [(1, 4096, 4096), (1, 4096, 14336), (32, 4096, 4096), (1024, 4096, 14336)]:
        x = torch.randn(M, K, dtype=torch.float16, device="cuda")

        # FP16 baseline
        w_fp16 = torch.randn(N, K, dtype=torch.float16, device="cuda")
        y_ref = torch.nn.functional.linear(x, w_fp16)

        # INT8: 模拟量化 → fused
        scale = w_fp16.abs().max(dim=1, keepdim=True).values / 127.0
        scale = scale.clamp(min=1e-12)
        w_int8 = (w_fp16 / scale).round().clamp(-128, 127).to(torch.int8)

        # 路径 1: dequant + F.linear (当前实现)
        w_dequant = w_int8.to(torch.float16) * scale
        y_dequant = torch.nn.functional.linear(x, w_dequant)

        # 路径 2: fused kernel
        y_fused = w8a16_gemm(x, w_int8, scale)

        # 验证
        dequant_err = (y_dequant - y_ref).abs().max().item()
        fused_err = (y_fused - y_ref).abs().max().item()
        fused_vs_dequant_err = (y_fused - y_dequant).abs().max().item()

        print(f"M={M:>4} K={K:>5} N={N:>5}  "
              f"dequant_err={dequant_err:.6f}  "
              f"fused_err={fused_err:.6f}  "
              f"fused_vs_dequant={fused_vs_dequant_err:.6f}")

    print("正确性测试完成。")


if __name__ == "__main__":
    _test_correctness()