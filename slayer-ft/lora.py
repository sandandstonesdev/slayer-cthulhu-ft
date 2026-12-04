"""Native nn.Linear LoRA adapters for Slayer1B.

Conventions (official tutorials):
- LoRA is injected only into attention/MLP linears inside ``blocks.*``
  (targets: qkv, proj, mlp.gate, mlp.up, mlp.down) -> 100 linear layers.
- Adapter weights are kept in fp32 even when the base weights are bf16.
- Base weights are frozen and preserved bit-exact (merge is a separate step).

Project convention (Cthulhu-FT): rank 32 / alpha 32 EVERYWHERE (CPT, SFT,
bench, generate, merge). Scripts read rank/alpha from the adapter payload
when available; the default here is still 32/32.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_TARGETS: tuple[str, ...] = ("qkv", "proj", "mlp.gate", "mlp.up", "mlp.down")


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear: ``y = base(x) + B(A(dropout(x))) * scaling``."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: int = 32, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(rank, base.in_features,
                                          dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank,
                                          dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # B starts at zero -> the wrapped module behaves exactly like the base.
        self.base.requires_grad_(False)

    def forward(self, x):
        lora = F.linear(F.linear(self.dropout(x), self.A), self.B) * self.scaling
        return self.base(x) + lora.to(x.dtype)


def is_target(name: str, targets: Iterable[str]) -> bool:
    """True for nn.Linear modules inside blocks.* whose leaf name matches a target."""
    return name.startswith("blocks.") and any(name.endswith("." + t) for t in targets)


def inject(model: nn.Module, rank: int = 32, alpha: int = 32, dropout: float = 0.0,
          targets: Iterable[str] = DEFAULT_TARGETS) -> list[str]:
    """Replace target linears with LoRALinear wrappers; freeze everything else.

    Returns the list of wrapped module names (kept for logging/tests).
    """
    model.requires_grad_(False)
    names: list[str] = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and is_target(name, targets):
            parent, leaf = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), leaf,
                    LoRALinear(module, rank, alpha, dropout))
            names.append(name)
    if not names:
        raise ValueError("No LoRA target modules matched — check the model structure")
    return names


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """CPU copy of every trainable (adapter) parameter, keyed by full name."""
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
