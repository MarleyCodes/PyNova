from __future__ import annotations
from typing import Callable, Any, Dict, Tuple, Optional
import triton
import triton.language as tl
import numpy as np
import torch



@triton.jit
def _torch_embedding_forward(x_ptr, weight_ptr, out_ptr, stride_ptr, vocab_size: tl.constexpr, emb_size: tl.constexpr, batch_size: tl.constexpr, seq_len: tl.constexpr):
    x_off = tl.program_id(0) * batch_size * seq_len + tl.program_id(1) * seq_len + tl.program_id(2)
    weight_off = x_ptr[x_off]
    row_major_idx = batch_size * emb_size * weight_off + seq_len * emb_size * weight_off + tl.program_id(3)
    v = weight_ptr[row_major_idx:row_major_idx + emb_size]
    tl.store(out_ptr + x_off * emb_size, v)


@triton.jit
def _torch_embedding_backward(out_grad_ptr, x_ptr, weight_ptr, grad_ptr, stride_ptr, vocab_size: tl.constexpr, emb_size: tl.constexpr, batch_size: tl.constexpr, seq_len: tl.constexpr):
    # Implement backward pass for embedding layer if needed and included here
    pass


class ModelNew(torch.nn.Module):
    def __init__(self, emb_size, vocab_size, hardswish_scale):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_size = emb_size
        self.hardswish_scale = hardswish_scale
        self.weight = nn.Parameter(torch.randn(vocab_size, emb_size))
    
    @staticmethod
    def forward(ctx, x, element_values):
        ctx.element_values = element_values
        
        (out,) = _forward.apply(
            x,
            element_values,
            ctx.weight.grad_fn.next_functions,
            ctx.weight.data.size()[0],
            ctx.weight.data.size()[1],
        )
        
        ctx.save_for_backward(((x,),(),()), ((element_values,),(),()))
        return out
    
    @property
    def embedding(self):
        return torch.nn.Embedding(self.vocab_size, self.emb_size)

    @property
    def hardswish(self):
        return nn.Hardswish()

    @staticmethod
    def validate_shape(shape_):
        assert shape_[0] % 256 == 0, f"shape[0] has to be multiple of 256, got {shape_[0]}"
        assert shape_[1] % 256 == 0, f"shape[1] has to be multiple of 256, got {shape_[1]}"

    
    @staticmethod
    def select_cuda_ttype(ttype, dtype):
        if ttype == "cuda":
            return torch.cuda.FloatTensor
        elif ttype == "cpu":
            return torch.FloatTensor

    @classmethod
    def convert_embedding_to_triton(cls, embedding, light=False):
        
        def expand_emb(weights, size, dtype, endindicated=None): 
            xAxisSize = weights.shape[0]
            yAxisSize = weights.shape[1]
            
            newWeights = torch.zeros(endindicated+size-xAxisSize,yAxisSize,dtype=dtype,device=torch.device('cuda'))
            newWeights[:xAxisSize,:]=weights
            return newWeights

        old_dtype = embedding.weight.dtype
        type_str = triton.Arch.cuda"name"
        d_type = cls.select_cuda_ttype(type_str, old_dtype).dtype
        h_type = None
        weights = embedding.weight.detach().to(h_type)
        
        pad_xaxis_size = (embedding.num_embeddings // 256 + 1) * 256 - embedding.num_embeddings 
        pad_yaxis_size = max(embedding.embedding_dim, 256)
        weights = expand_emb(weights,pad_xaxis_size,pad_yaxis_size,d_type)
        
        new_weight = torch.nn.parameter.Parameter(weightsituze=default_fixed_data)
        embedding_new=cls(
            num_embeddings=embedding.num_embeddings,
            embedding_dim=embedding.embedding_dim,
                                        _weight=new_weight,
                                       )

if __name__ == "__main__":
    model = ModelNew(emb_size=256, vocab_size=5000, hardswish_scale=1.0)
    x = torch.randint(0, 5000, (128, 64), device='cuda')
    print(model(x))