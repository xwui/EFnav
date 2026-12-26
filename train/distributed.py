from __future__ import annotations

import datetime
import os
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @classmethod
    def initialize(cls, cfg, fallback_device: str) -> "DistributedContext":
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        configured = bool(cfg.get("enabled", False)) if cfg is not None else False
        enabled = configured or world_size > 1

        if enabled and world_size > 1:
            if os.name == "nt":
                raise RuntimeError("Formal NCCL distributed training is supported on Linux only.")
            if not torch.cuda.is_available():
                raise RuntimeError("Distributed training requires CUDA.")
            backend = str(cfg.get("backend", "nccl"))
            if backend != "nccl":
                raise ValueError(f"Formal distributed backend must be nccl, got {backend!r}.")
            timeout_minutes = int(cfg.get("timeout_minutes", 120))
            if timeout_minutes <= 0:
                raise ValueError("distributed.timeout_minutes must be positive.")
            device = torch.device(fallback_device)
            if device.type != "cuda" or device.index is None:
                raise ValueError(
                    "Distributed training requires an indexed CUDA fallback device, "
                    f"got {fallback_device!r}."
                )
            torch.cuda.set_device(device.index)
            if not dist.is_initialized():
                dist.init_process_group(
                    backend=backend,
                    timeout=datetime.timedelta(minutes=timeout_minutes),
                )
        else:
            enabled = False
            rank = 0
            local_rank = 0
            world_size = 1
            device = torch.device(fallback_device)

        return cls(enabled, rank, local_rank, world_size, device)

    def barrier(self) -> None:
        if self.enabled:
            if self.device.index is None:
                raise RuntimeError(f"Distributed CUDA device has no index: {self.device}")
            dist.barrier(device_ids=[self.device.index])

    def close(self) -> None:
        if self.enabled and dist.is_initialized():
            dist.destroy_process_group()

    def broadcast_bool(self, value: bool) -> bool:
        flag = torch.tensor(int(value), device=self.device, dtype=torch.int32)
        if self.enabled:
            dist.broadcast(flag, src=0)
        return bool(flag.item())

    def sum_int(self, value: int) -> int:
        total = torch.tensor(int(value), device=self.device, dtype=torch.int64)
        if self.enabled:
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return int(total.item())

    def mean_std(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        value64 = value.detach().to(dtype=torch.float64)
        moments = torch.stack(
            (
                value64.sum(),
                value64.square().sum(),
                torch.tensor(float(value.numel()), device=value.device, dtype=torch.float64),
            )
        )
        if self.enabled:
            dist.all_reduce(moments, op=dist.ReduceOp.SUM)
        count = moments[2].clamp_min(1.0)
        mean = moments[0] / count
        variance = (moments[1] - moments[0].square() / count) / (count - 1.0).clamp_min(1.0)
        return mean.to(value.dtype), variance.clamp_min(0.0).sqrt().to(value.dtype)

    def batch_moments(
        self,
        value: torch.Tensor,
        feature_ndims: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reduce_dims = tuple(range(value.dim() - feature_ndims))
        value64 = value.detach().to(dtype=torch.float64)
        local_sum = value64.sum(dim=reduce_dims)
        local_sq_sum = value64.square().sum(dim=reduce_dims)
        local_count = value.numel() // max(local_sum.numel(), 1)
        count = torch.tensor(float(local_count), device=value.device, dtype=torch.float64)
        if self.enabled:
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_sq_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        count = count.clamp_min(1.0)
        return (local_sum / count).to(value.dtype), (local_sq_sum / count).to(value.dtype)

    def mean_scalars(self, values: Mapping[str, float]) -> dict[str, float]:
        if not self.enabled:
            return {key: float(value) for key, value in values.items()}
        keys = sorted(values)
        packed = torch.tensor(
            [float(values[key]) for key in keys],
            device=self.device,
            dtype=torch.float64,
        )
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed /= self.world_size
        return {key: float(packed[index].item()) for index, key in enumerate(keys)}

    def max_scalars(self, values: Mapping[str, float]) -> dict[str, float]:
        """Return the slowest-rank value for each identically keyed scalar."""
        keys = sorted(values)
        if not keys:
            return {}
        packed = torch.tensor(
            [float(values[key]) for key in keys],
            device=self.device,
            dtype=torch.float64,
        )
        if self.enabled:
            dist.all_reduce(packed, op=dist.ReduceOp.MAX)
        host_values = packed.detach().cpu().tolist()
        return {key: float(host_values[index]) for index, key in enumerate(keys)}

    def mean_from_sums_counts(
        self,
        values: Mapping[str, tuple[torch.Tensor | float, int]],
    ) -> tuple[dict[str, float], dict[str, int]]:
        """Globally reduce scalar sums/counts with one device synchronization."""
        keys = sorted(values)
        if not keys:
            return {}, {}

        packed_parts = []
        for key in keys:
            local_sum, local_count = values[key]
            sum_tensor = torch.as_tensor(
                local_sum,
                device=self.device,
                dtype=torch.float64,
            )
            if sum_tensor.numel() != 1:
                raise ValueError(
                    f"Metric {key!r} sum must be scalar, got shape {tuple(sum_tensor.shape)}."
                )
            packed_parts.extend(
                (
                    sum_tensor.reshape(()),
                    torch.tensor(
                        int(local_count),
                        device=self.device,
                        dtype=torch.float64,
                    ),
                )
            )

        packed = torch.stack(packed_parts)
        if self.enabled:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        host_values = packed.detach().cpu().tolist()

        means = {}
        counts = {}
        for index, key in enumerate(keys):
            total_sum = float(host_values[2 * index])
            total_count = int(round(host_values[2 * index + 1]))
            counts[key] = total_count
            if total_count > 0:
                means[key] = total_sum / total_count
        return means, counts

    def weighted_mean_scalars(
        self,
        values: Mapping[str, float],
        local_count: int,
    ) -> tuple[dict[str, float], int]:
        keys = sorted(values)
        packed = torch.tensor(
            [float(values[key]) * local_count for key in keys] + [float(local_count)],
            device=self.device,
            dtype=torch.float64,
        )
        if self.enabled:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        total_count = int(packed[-1].item())
        if total_count <= 0:
            raise RuntimeError("Distributed metric reduction received no samples.")
        return (
            {key: float((packed[index] / total_count).item()) for index, key in enumerate(keys)},
            total_count,
        )
