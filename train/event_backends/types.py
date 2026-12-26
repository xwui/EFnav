"""Typed outputs shared by event-camera backends and the RL environment."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EventPacketBatch:
    """One fixed-shape event packet slot per environment."""

    observation: torch.Tensor
    valid: torch.Tensor
    is_new: torch.Tensor
    timestamp_us: torch.Tensor
    window_start_us: torch.Tensor
    window_dt_us: torch.Tensor
    capture_id: torch.Tensor
    generation_id: torch.Tensor
    on_count: torch.Tensor
    off_count: torch.Tensor
    density: torch.Tensor

    def validate(self, num_envs: int, channels: int, height: int, width: int) -> None:
        expected_obs = (num_envs, channels, height, width)
        if tuple(self.observation.shape) != expected_obs:
            raise ValueError(
                f"Event observation shape mismatch: expected {expected_obs}, "
                f"got {tuple(self.observation.shape)}"
            )
        for name in (
            "valid",
            "is_new",
            "timestamp_us",
            "window_start_us",
            "window_dt_us",
            "capture_id",
            "generation_id",
            "on_count",
            "off_count",
            "density",
        ):
            value = getattr(self, name)
            if tuple(value.shape) != (num_envs, 1):
                raise ValueError(
                    f"EventPacketBatch.{name} must have shape {(num_envs, 1)}, "
                    f"got {tuple(value.shape)}"
                )
