"""
CPU Compatibility Patch for HairFastGAN
========================================
This module monkey-patches PyTorch CUDA operations to run on CPU.
MUST be imported BEFORE any other project imports.
"""

import torch
import torch.nn as nn

# ============================================================
# 1. Patch torch.load to always use map_location='cpu'
# ============================================================
_original_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    # Force map_location to 'cpu' regardless of what was specified
    kwargs['map_location'] = 'cpu'
    return _original_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

# ============================================================
# 2. Patch torch.Tensor.cuda() to be a no-op (return self)
# ============================================================
_original_tensor_cuda = torch.Tensor.cuda


def _patched_tensor_cuda(self, *args, **kwargs):
    return self


torch.Tensor.cuda = _patched_tensor_cuda

# ============================================================
# 3. Patch torch.nn.Module.cuda() to be a no-op (return self)
# ============================================================
_original_module_cuda = nn.Module.cuda


def _patched_module_cuda(self, *args, **kwargs):
    return self


nn.Module.cuda = _patched_module_cuda

# ============================================================
# 3b. Patch Tensor.to() and Module.to() to redirect cuda -> cpu
# ============================================================
_original_tensor_to = torch.Tensor.to


def _patched_tensor_to(self, *args, **kwargs):
    # Redirect any cuda device to cpu
    if args:
        first = args[0]
        if isinstance(first, torch.device) and first.type == 'cuda':
            args = (torch.device('cpu'),) + args[1:]
        elif isinstance(first, str) and 'cuda' in first:
            args = ('cpu',) + args[1:]
    if 'device' in kwargs:
        dev = kwargs['device']
        if isinstance(dev, torch.device) and dev.type == 'cuda':
            kwargs['device'] = torch.device('cpu')
        elif isinstance(dev, str) and 'cuda' in dev:
            kwargs['device'] = 'cpu'
    return _original_tensor_to(self, *args, **kwargs)


torch.Tensor.to = _patched_tensor_to

_original_module_to = nn.Module.to


def _patched_module_to(self, *args, **kwargs):
    # Redirect any cuda device to cpu
    if args:
        first = args[0]
        if isinstance(first, torch.device) and first.type == 'cuda':
            args = (torch.device('cpu'),) + args[1:]
        elif isinstance(first, str) and 'cuda' in first:
            args = ('cpu',) + args[1:]
    if 'device' in kwargs:
        dev = kwargs['device']
        if isinstance(dev, torch.device) and dev.type == 'cuda':
            kwargs['device'] = torch.device('cpu')
        elif isinstance(dev, str) and 'cuda' in dev:
            kwargs['device'] = 'cpu'
    return _original_module_to(self, *args, **kwargs)


nn.Module.to = _patched_module_to

# ============================================================
# 4. Patch torch.cuda.is_available to return False
# ============================================================
torch.cuda.is_available = lambda: False

# ============================================================
# 5. Patch torch.cuda.FloatTensor and ByteTensor
# ============================================================
torch.cuda.FloatTensor = torch.FloatTensor
torch.cuda.ByteTensor = torch.ByteTensor

# ============================================================
# 6. Disable cudnn flags safely
# ============================================================
torch.backends.cudnn.enabled = False
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

# ============================================================
# 7. Patch clip.load to always use device='cpu'
# ============================================================
try:
    import clip
    _original_clip_load = clip.load

    def _patched_clip_load(name, device="cpu", *args, **kwargs):
        return _original_clip_load(name, device="cpu", *args, **kwargs)

    clip.load = _patched_clip_load
except ImportError:
    pass

print("[cpu_patch] All CUDA calls patched for CPU execution.")
