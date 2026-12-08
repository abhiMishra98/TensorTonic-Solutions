import torch
import triton
import triton.language as tl

@triton.jit
def row_softmax_kernel(x_ptr, out_ptr, row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    """
    Returns nothing; writes normalized rows through out_ptr.
    """
    pid = tl.program_id(0)
    sAddr = pid*row_stride
    rowMax = -float("inf")
    den = 0.0
    
    for k in range (0,n_cols,BLOCK_SIZE):
        offs_x = k + tl.arange(0,BLOCK_SIZE) #think how you want the offs_x to start anyways, picture it in your head
        x_ptrs = x_ptr + offs_x + sAddr #you need to consider sAddr in here as well
        mask = offs_x < n_cols
        x = tl.load(x_ptrs, mask = mask, other = -float("inf"))
        rowMax = tl.maximum(rowMax, tl.max(x,axis=0))

    for k in range (0,n_cols,BLOCK_SIZE):
        offs_x = k + tl.arange(0,BLOCK_SIZE) #think how you want the offs_x to start anyways, picture it in your head
        x_ptrs = x_ptr + offs_x + sAddr #you need to consider sAddr in here as well
        mask = offs_x < n_cols
        x = tl.load(x_ptrs, mask = mask, other = -float("inf"))
        den += tl.sum(tl.exp(x - rowMax))
    
    for k in range (0,n_cols,BLOCK_SIZE):
        offs_x = k + tl.arange(0,BLOCK_SIZE) #think how you want the offs_x to start anyways, picture it in your head
        x_ptrs = x_ptr + offs_x + sAddr #you need to consider sAddr in here as well
        mask = offs_x < n_cols
        x = tl.load(x_ptrs, mask = mask, other = -float("inf"))
        num = tl.exp(x - rowMax)
        y = num/den

        y_ptrs = out_ptr + offs_x + pid*n_cols  #not used row stride because row stride can be used only when tensors are contiguous
        tl.store(y_ptrs,y,mask = mask)
    pass

def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError("x must be a nonempty-width matrix")
    if x.shape != out.shape or x.device != out.device or x.dtype != out.dtype:
        raise ValueError("x and out must have matching shape, device, and dtype")
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("x must be a supported CUDA tensor")
    if x.stride(1) != 1 or not out.is_contiguous():
        raise ValueError("input columns and output must be contiguous")
    if x.shape[1] > 65536:
        raise ValueError("row width exceeds the supported limit")
    if x.shape[0] == 0:
        return
    kernel_x = x
    kernel_out = out
    if x.dtype == torch.bfloat16:
        kernel_x = x.to(torch.float32)
        kernel_out = torch.empty_like(x, dtype=torch.float32)
    block_size = triton.next_power_of_2(x.shape[1])
    grid = (x.shape[0],)
    row_softmax_kernel[grid](
        kernel_x,
        kernel_out,
        kernel_x.stride(0),
        x.shape[1],
        BLOCK_SIZE=block_size,
    )
    if kernel_out is not out:
        out.copy_(kernel_out)
