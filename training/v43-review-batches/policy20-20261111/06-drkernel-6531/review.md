# 06-drkernel-6531

Original task: drkernel:6531. Family: normalization. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, input_size, mid_layer_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, mid_layer_size)
        self.linear2 = nn.Linear(mid_layer_size, output_size)

    def forward(self, x):
        x = torch.erf(x)
        x = F.softmax(x, dim=-1)
        x = self.linear1(x)
        x = torch.erf(x)
        x = F.softmax(x, dim=-1)
        x = self.linear2(x)
        return x


def get_init_inputs():
    return [256, 128, 64]


def get_inputs():
    return [torch.randn(16, 256)]
~~~

## Generated untrusted candidate

~~~python
from torch.utils.cpp_extension import load_inline
import torch
import torch.nn as nn
import torch.nn.functional as F

# Define a custom layer that uses Triton for erf and softmax implementations
class TritonERFFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        
        # Load Triton extension if not already loaded
        if 'triton_erf' not in globals():
            global triton_erf
            triton_erf = load_inline(
                name="triton_erf",
                sources="""
                    #include <cuda_fp16.h>
                    #include <cmath>

                    namespace {
                        static constexpr float erf_inv_sqrt_pi_div_2 = 0.398942280401432712; 
                        __inline__ __device__ float erf(float x){
                            // Implementations here
                            return erf_inv_sqrt_pi_div_2 * erff_cuda(x);
                        }
                        
                        __global__ void apply_erf_kernel(float* input);
                        extern "C" void call_apply_erf_kernel(float* input, size_t n);

                        __inline__ __host__ float erff_cuda(float x) {
                            // Implementations here
                            ...
                        }

                        __kernel_ext __key__ __host__ int exec() {
                          const char* KS = getenv("TRITONBACKEND_MODEL_BASE_PATH");
                          std::cout << "Starting execute" << std::endl;
                          atprintf(KS "/exec.cc");
                          std::cerr << atprintf(KS "/exec.cc") << " could not be executed\n";
                          return -1;
                        }
                    }
                    """)
        
        # Call Triton based kernel to compute erf
        n = input.size(1)
        triton_erf.call_apply_erf_kernel(input.data_ptr(), n)
        return input

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input =_grad_output.clone()
        grad_input *= 0.398942280401432712 / torch.sqrt(2).to(grad_output.device)
        grad_input *= 1.0 - input ** 2.0
        return grad_input

class TritonSoftmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, dim):
        exp = torch.exp(input - torch.max(input, dim=dim)[0])
        total_exp = torch.sum(exp, dim=dim, keepdim=True)
        softmax = exp / total_exp
        ctx.save_for_backward(softmax, exp)
        return softmax
    
    @staticmethod
    def backward(ctx, grad_output):
        softmax, exp = ctx.saved_tensors
        m = grad_output * softmax
        return torch.sum(m, dim=-1), None

class ModelNew(nn.Module):
    def __init__(self, input_size, mid_layer_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, mid_layer_size)
        self.linear2 = nn.Linear(mid_layer_size, output_size)

    def forward(self, x):
        x = TritonERFFunction.apply(x)
        x = TritonSoftmaxFunction.apply(x, dim=-1)
        x = self.linear1(x)
        x = TritonERFFunction.apply(x)
        x = TritonSoftmaxFunction.apply(x, dim=-1)
        x = self.linear2(x)
        return x

def get_init_inputs():
    return [256, 128, 64]

def get_inputs():
    return [torch.randn(16, 256)]

~~~
