from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True):
        self.decay = decay
        self.warmup = warmup
        self.num_updates = 0
        raw = model.module if hasattr(model, "module") else model
        self.model = copy.deepcopy(raw).eval().requires_grad_(False)
        self._src_ref: nn.Module | None = None
        self._ema_float: list[torch.Tensor] = []
        self._src_float: list[torch.Tensor] = []
        self._ema_other: list[torch.Tensor] = []
        self._src_other: list[torch.Tensor] = []
        self._bind(model)

    def _bind(self, model: nn.Module) -> None:
        raw = model.module if hasattr(model, "module") else model
        if self._src_ref is raw:
            return
        src_sd = raw.state_dict()
        ema_sd = self.model.state_dict()
        self._ema_float, self._src_float = [], []
        self._ema_other, self._src_other = [], []
        for k, v in ema_sd.items():
            sv = src_sd[k]
            if v.dtype.is_floating_point and v.device == sv.device:
                self._ema_float.append(v)
                self._src_float.append(sv)
            else:
                self._ema_other.append(v)
                self._src_other.append(sv)
        self._src_ref = raw

    @torch.no_grad()
    def update(self, model: nn.Module, step: int | None = None):
        self._bind(model)
        self.num_updates = (self.num_updates + 1) if step is None else int(step)
        decay = (
            min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
            if self.warmup
            else self.decay
        )
        weight = 1.0 - decay
        if self._ema_float:
            torch._foreach_lerp_(self._ema_float, self._src_float, weight)
        for v, sv in zip(self._ema_other, self._src_other):
            if v.dtype.is_floating_point:
                v.lerp_(sv.to(v.device), weight)
            else:
                v.copy_(sv.to(v.device))


# for inference
def load_model_from_checkpoint(
    path: str | Path,
    use_ema: bool = True,
    device: str = "cpu",
) -> tuple[nn.Module, dict]:
    from flowar.config import model_config
    from flowar.models.model import FlowARBRep

    ckpt = torch.load(path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})

    config = model_config(args)

    model = FlowARBRep(config=config)

    state_dict = None
    if use_ema and "ema_state_dict" in ckpt:
        state_dict = ckpt["ema_state_dict"]
        if hasattr(state_dict, "state_dict"):
            state_dict = state_dict.state_dict()
    if state_dict is None:
        state_dict = ckpt.get("model_state_dict", ckpt.get("model", ckpt))

    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval(), ckpt
