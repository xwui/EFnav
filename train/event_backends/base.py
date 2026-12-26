"""Common interface for online event-camera backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch

from .types import EventPacketBatch


class EventBackend(ABC):
    """Stateful batched event-camera runtime."""

    @abstractmethod
    def capture(self, sim_time_s: float) -> EventPacketBatch:
        """Process the current official camera render at ``sim_time_s``."""

    @abstractmethod
    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        """Reset all environments or only ``env_ids``."""

    def close(self) -> None:
        """Release optional backend resources."""
