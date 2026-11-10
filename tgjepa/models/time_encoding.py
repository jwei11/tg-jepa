import numpy as np
import torch
from torch import nn


class TimeEncoding(nn.Module):
    """DyGLib-style time encoding cos(w * dt + b), w_i = 1 / 10**linspace(0, 9, d).

    Computed in float32 outside autocast: dt can be ~1e9 and would overflow fp16
    inside an autocast Linear.
    """

    def __init__(self, dim: int = 100, trainable: bool = False):
        super().__init__()
        self.dim = dim
        w = torch.from_numpy(1.0 / 10 ** np.linspace(0, 9, dim, dtype=np.float32))
        self.w = nn.Parameter(w, requires_grad=trainable)
        self.b = nn.Parameter(torch.zeros(dim), requires_grad=trainable)

    def forward(self, dt: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=dt.device.type, enabled=False):
            return torch.cos(dt.float().unsqueeze(-1) * self.w.float() + self.b.float())
