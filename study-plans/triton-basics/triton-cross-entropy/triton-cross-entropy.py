import torch
import triton
import triton.language as tl

@triton.jit
def cross_entropy_kernel(
    logits_ptr, target_ptr, loss_out_ptr,
    stride_logits_row,
    B, C,
    BLOCK_SIZE: tl.constexpr,
):
    # Write code here
    pid = tl.program_id(0)
    start = pid*stride_logits_row
    offs = start + tl.arange(0,BLOCK_SIZE)
    
    logits_ptrs = logits_ptr + offs
    mask = tl.arange(0,BLOCK_SIZE) < C #since each program handles one row, tl.arange(0,BLOCK_SIZE) should be    
    #included and not start 
    logits = tl.load(logits_ptrs, mask=mask, other = -float("inf"))
    row_max = tl.max(logits)
    logits_exp = tl.exp(logits - row_max)
    log_logits = tl.log(tl.sum(logits_exp)) + row_max

    # IMPORTANT - Understand the below conceptually and not just through implementation
    # target matrix has lesser elements than the logits
    t = tl.load(target_ptr + pid)                    # 1. Take the row from the target matrix, we are calculating 
    logits_t = tl.load(logits_ptr + start + t)       # 2. Select the corresponding element from the model output
    tl.atomic_add(loss_out_ptr, log_logits - logits_t) 
    pass


def solve(logits: torch.Tensor, target: torch.Tensor, loss_out: torch.Tensor) -> None:
    """Launch the cross-entropy kernel: one program per row, atomic accumulate, then divide by B."""
    B, C = logits.shape
    BLOCK_SIZE = triton.next_power_of_2(C)
    loss_out.zero_()
    grid = (B,)
    cross_entropy_kernel[grid](
        logits, target, loss_out,
        logits.stride(0),
        B, C,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    loss_out.div_(B)