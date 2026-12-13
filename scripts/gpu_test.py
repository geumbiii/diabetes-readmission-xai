import os
import torch

print("===== PYTORCH GPU TEST =====")
print("Hostname:", os.uname().nodename)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU was not detected!")

print("GPU count:", torch.cuda.device_count())
print("GPU name:", torch.cuda.get_device_name(0))

device = torch.device("cuda:0")

a = torch.randn(3000, 3000, device=device)
b = torch.randn(3000, 3000, device=device)
c = torch.matmul(a, b)

torch.cuda.synchronize()

print("Tensor device:", c.device)
print("Matrix multiplication shape:", c.shape)
print("Result mean:", c.mean().item())
print(
    "GPU memory allocated (MB):",
    round(torch.cuda.memory_allocated(0) / 1024**2, 2)
)

print("PYTORCH GPU TEST SUCCESSFUL")
