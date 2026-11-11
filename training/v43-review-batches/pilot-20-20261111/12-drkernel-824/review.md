# 12-drkernel-824

Original task: drkernel:824. Family: reduction. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, reduction_factor, positive_weight, negative_weight, loss_weight):
        super().__init__()
        self.reduction_factor = reduction_factor
        self.positive_weight = positive_weight
        self.negative_weight = negative_weight
        self.loss_weight = loss_weight

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor):
        positive_loss = nn.functional.mse_loss(
            predictions * self.positive_weight, targets * self.positive_weight, reduction="none"
        ).mean(dim=1)
        negative_loss = nn.functional.mse_loss(
            predictions * self.negative_weight, targets * self.negative_weight, reduction="none"
        ).mean(dim=1)
        loss = (positive_loss + negative_loss) * self.loss_weight / self.reduction_factor
        return torch.max(torch.clamp(loss, min=0.0), torch.tensor(0.0))


# Define the get_init_inputs function
def get_init_inputs():
    return [1, 5, -5, 1]


# Define the get_inputs function
def get_inputs():
    predictions = torch.randn(16, 32, requires_grad=True)
    targets = torch.randn(16, 32)
    return [predictions, targets]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import triton
import triton.language as tl

class ModelNew(torch.nn.Module):
    def __init__(self, reduction_factor, positive_weight, negative_weight, loss_weight):
        super().__init__()
        self.reduction_factor = reduction_factor
        self.positive_weight = positive_weight
        self.negative_weight = negative_weight
        self.loss_weight = loss_weight

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor):
        positive_loss = self._mse_loss(predictions * self.positive_weight, targets * self.positive_weight)
        negative_loss = self._mse_loss(predictions * self.negative_weight, targets * self.negative_weight)
        loss = (positive_loss + negative_loss) * self.loss_weight / self.reduction_factor
        return torch.max(torch.clamp(loss, min=0.0), torch.tensor(0.0))

    @staticmethod
    @triton.jit(device=True, fastmath=True)
    def _mse_loss_kernel(predictions_ptr, targets_ptr, loss_ptr, n_elements, positive_weight, negative_weight, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        block_end = min(block_start + BLOCK_SIZE, n_elements)
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < block_end
        predictions = tl.load(predictions_ptr + offsets, mask=mask)
        targets = tl.load(targets_ptr + offsets, mask=mask)
        loss = tl.sum((predictions - targets) ** 2, axis=0) / n_elements
        tl.store(loss_ptr + pid, loss, mask=mask)

    def _mse_loss(self, predictions: torch.Tensor, targets: torch.Tensor):
        n_elements = predictions.numel()
        BLOCK_SIZE = 1024
        loss = torch.empty((n_elements,), device=predictions.device, dtype=predictions.dtype)
        grid = lambda META: (triton.cdiv(n_elements, META['BLOCK_SIZE']),)
        self._mse_loss_kernel[grid](predictions, targets, loss, n_elements, self.positive_weight, self.negative_weight, BLOCK_SIZE=BLOCK_SIZE)
        return loss.mean(dim=1)

# Define the get_init_inputs function
def get_init_inputs():
    return [1, 5, -5, 1]

# Define the get_inputs function
def get_inputs():
    predictions = torch.randn(16, 32, requires_grad=True)
    targets = torch.randn(16, 32)
    return [predictions, targets]

~~~
