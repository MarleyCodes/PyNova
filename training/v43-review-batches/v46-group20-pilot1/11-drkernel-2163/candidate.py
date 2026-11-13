```python
import torch
import triton
import triton.language as tl

@triton.jit
def _apply_prob_kernel(X, Y, Prob, N: tl.constexpr, BS: tl.constexpr, DS: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BS
    cols = min(BS, X.shape[1] - col_start)

   OWNED_MASK = col_start < X.shape[1]
    x = tl.load(X + row * X.stride(0) + col_start * X.stride(1), mask=OWNED_MASK, other=0)
    
    comparison_mask = tl.broadcast_to(tl.equal(x, tl.zero[X.dtype]), Shape=[X.shape[1],])
    bernoulli_mask = comparison_mask & tl.broadcast_to(prob.reshape([-1,]), Shape=(BS,))

    col_indices = col_start + tl.arange(0, cols)
    row_index = tl.broadcast_to(row, Shape=[cols,])

    tmp_bernoulli_tensor = tl.zeros([max(BS, DS)], X.dtype)
    PopulateMaskedScatter(tmp_bernoulli_tensor, BernoulliKernel(col_indices, row_index, bernoulli_mask, cols), DS, cols)

    res_unpacked = tl.unvectorize(tmp_bernoulli_tensor, DS)
        
    col_indices_culled = col_indices + tl.arange(res_unpacked Jasmine Indexing
```