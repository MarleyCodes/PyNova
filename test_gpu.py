
import torch
import triton

print("PyTorch:", torch.__version__)
print("Triton:", triton.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

assert torch.cuda.is_available(), "CUDA GPU unavailable"

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))

# Create two matrices in GPU memory
a = torch.randn(2048, 2048, device=device)
b = torch.randn(2048, 2048, device=device)

# Multiply the matrices using the GPU
c = torch.matmul(a, b)

# Wait for the GPU to finish
torch.cuda.synchronize()

print("Result shape:", tuple(c.shape))
print("All values finite:", torch.isfinite(c).all().item())
print("GPU computation successful!")
