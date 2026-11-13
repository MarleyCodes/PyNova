import torch
import triton
import triton.language as tl

class AttentionKernel:
    @staticmethod
    @triton.jit
    def apply(x: tl.Tensor, out: tl.Tensor, N: tl.constexpr, self_attn: tl.constexpr):
        row = tl.program_id(0)
        col_start = row * N
        col_end = col_start + N

        x_row = tl.load(x + row * N * N)
        out_row = out + row * N * N
        
        for col in range(col_start, col_end):
            if col == row:
                continue
            x_col = tl.load(x + col * N)
            tl.atomic_add(out_row, x_col)

        for i in range(N):
            out_row[i] -= tl.load(x + row * N + i)
            out_row[i] /= N

class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        y = torch.empty_like(x)
        applies = AttentionKernel.apply[(self.input_size,)]
        applies[(x, y, self.input_size, True)]
        return y
