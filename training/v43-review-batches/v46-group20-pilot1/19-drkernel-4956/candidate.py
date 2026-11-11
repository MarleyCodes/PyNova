import torch
import triton
import triton.language as tl

@triton.jit
def _scaled_dot_product_attention_kernel(Q, K, V, Out, M, N, H, B: tl.constexpr):
    pid = tl.program_id(0)
    i = pid / B + tl.arange(N) * B
    j = pid % B + tl.arange(H) * B
    idx = tid() * N * H + i * H + j
    q = tl.load(Q + idx, mask=i < N, other=0).to(tl.float32)
    k = tl.load(K + idx, mask=i < N, other=0).to(tl.float32)
    v = tl.load(V + idx, mask=i < N, other=0).to(tl.float32)

    softmax_result = tl.exp(q @ tl.transpose(k)) / tl.sum(tl.exp(q @ tl.transpose(k)), axis=-1, keepdim=True)
    tmp = softmax_result * v
    tl.store(Out + idx, tmp.to(Q.dtype), mask=i < N)

class ModelNew(torch.nn.Module):
    def __init__(self, input_size, head_count):
        super().__init__()
        self.input_size = input_size
        self.head_count = head_count
        self.linear_q = torch.nn.Linear(input_size, input_size, bias=False)
        self.linear_k = torch.nn.Linear(input_size, input_size, bias=False)
        self.linear_v = torch.nn.Linear(input_size, input_size, bias=False)

    def forward(self, x):
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        query = self.linear_q(x)
        key = self.linear_k(x)
        value = self.linear_v(x)

        num_heads = self.head_count
        qkv_shape = (batch_size, seq_len, num_heads, -1)
        query = query.view(qkv_shape)
        key = key.view(qkv_shape)
        value = value.view(qkv_shape)

        out_shape = (batch_size, seq_len, -1)
        out = torch.zeros(out_shape, dtype=query.dtype, device=query.device)

        grid = (triton.cdiv(seq_len * num_heads, 256), 1)
        _scaled_dot_product_attention_kernel[(grid,)](query, key, value, out, seq_len, num_heads, batch_size * num_heads)
        
        return out.view(batch_size, seq_len, -1)
