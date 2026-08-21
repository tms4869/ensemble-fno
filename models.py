from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import nn

try:
    from neuralop.models import FNO
except ImportError as exc:
    FNO = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@dataclass(frozen=True)
class FNOConfig:
    n_modes: tuple[int, int]
    hidden_channels: int
    projection_channel_ratio: int
    n_layers: int = 4


def require_neuraloperator() -> None:
    if FNO is None:
        raise ImportError("This code requires neuraloperator and PyTorch.") from _IMPORT_ERROR


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def cap_modes(spatial_shape: Sequence[int], requested: int) -> tuple[int, int]:
    values = [max(2, min(int(requested), max(2, int(size) // 2))) for size in spatial_shape]
    if len(values) != 2:
        raise ValueError(f"FNO expects two realized spatial axes, received {tuple(spatial_shape)}.")
    return tuple(values)


BASE_MODE_CHOICES = (8, 12, 16, 20)
META_N_MODES = (16, 16)
META_HIDDEN_CHANNELS = 24
META_PROJECTION_RATIO = 2


def sample_base_config(input_shape: Sequence[int], rng: random.Random) -> dict[str, Any]:
    """Sample the exact base-FNO search space reported in the paper."""
    if len(tuple(input_shape[1:])) != 2:
        raise ValueError(
            f"Expected two spatial axes for the FNO benchmark, received input_shape={tuple(input_shape)}."
        )
    mode = int(rng.choice(BASE_MODE_CHOICES))
    return {
        "n_modes": [mode, mode],
        "hidden_channels": rng.choice([16, 24, 32]),
        "projection_channel_ratio": rng.choice([1, 2, 3]),
        "n_layers": 4,
        "lr": rng.choice([1e-3, 3e-3, 5e-3]),
        "weight_decay": rng.choice([2e-4, 5e-4, 8e-4]),
    }


def build_fno(config: dict[str, Any], in_channels: int, out_channels: int) -> nn.Module:
    require_neuraloperator()
    return FNO(
        n_modes=tuple(config["n_modes"]),
        in_channels=int(in_channels),
        out_channels=int(out_channels),
        hidden_channels=int(config["hidden_channels"]),
        n_layers=int(config.get("n_layers", 4)),
        projection_channel_ratio=int(config.get("projection_channel_ratio", 2)),
        positional_embedding="grid",
    )


def meta_config(k: int, spatial_shape: Sequence[int]) -> dict[str, Any]:
    """Return the FNO meta-learner configuration reported in the paper."""
    if len(tuple(spatial_shape)) != 2:
        raise ValueError(
            f"Expected two spatial axes for the meta-learner, received {tuple(spatial_shape)}."
        )
    return {
        "n_modes": list(META_N_MODES),
        "hidden_channels": META_HIDDEN_CHANNELS,
        "projection_channel_ratio": META_PROJECTION_RATIO,
        "n_layers": 4,
        "in_channels": int(k),
        "out_channels": 1,
    }


class DirectFNOMetaLearner(nn.Module):
    """Map K complete base-prediction fields directly to one solution field."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = dict(config)
        self.operator = build_fno(
            self.config,
            self.config["in_channels"],
            self.config.get("out_channels", 1),
        )

    def forward(self, prediction_fields: torch.Tensor) -> torch.Tensor:
        return self.operator(prediction_fields)
