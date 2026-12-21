import torch

# Check for GPU and MPS support and set the device accordingly
GPU_SUPPORTED = torch.cuda.is_available()
MPS_SUPPORTED = torch.backends.mps.is_available()
DEVICE = 'mps' if MPS_SUPPORTED else 'cuda' if GPU_SUPPORTED else 'cpu'
