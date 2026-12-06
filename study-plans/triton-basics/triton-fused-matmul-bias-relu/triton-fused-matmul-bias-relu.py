import torch
import triton
import triton.language as tl


@triton.jit
def fused_matmul_bias_relu_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Write code here
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    start_n = pid_n * BLOCK_N
    start_m = pid_m * BLOCK_M
    start_k = tl.arange(0,BLOCK_K)

    offs_m = start_m + tl.arange(0,BLOCK_M)
    offs_n = start_n + tl.arange(0,BLOCK_N)

    acc = tl.zeros((BLOCK_M,BLOCK_N), dtype=tl.float32)

    for k in range (0,K,BLOCK_K):
        offs_k = k + tl.arange(0,BLOCK_K)
        
        a_ptrs = a_ptr + offs_m[:,None]*stride_am + offs_k[None,:]*stride_ak
        b_ptrs = b_ptr + offs_k[:,None]*stride_bk + offs_n[None,:]*stride_bn

        maskA = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        maskB = (offs_k[:, None] < K) & (offs_n[None, :] < N)

        a = tl.load(a_ptrs,mask = maskA, other=0.0)
        b = tl.load(b_ptrs,mask = maskB, other=0.0)

        acc += tl.dot(a,b,input_precision = "ieee")

    bias = tl.load(bias_ptr + offs_n, mask = offs_n < N, other = 0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=mask_c)
    pass


def solve(A: torch.Tensor, B: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> None:
    """Launch fused kernel: out = relu(A @ B + bias)."""
    M, K = A.shape
    K2, N = B.shape
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    fused_matmul_bias_relu_kernel[grid](
        A, B, bias, out,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )