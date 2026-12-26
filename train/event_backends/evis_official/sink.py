"""Aggregate EVIS events on the GPU."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ..types import EventPacketBatch


class EvisGpuEventSink:
    """Aggregate one official-EVIS event packet into a fixed two-channel tensor."""

    def __init__(
        self,
        *,
        camera_name: str,
        num_envs: int,
        native_height: int,
        native_width: int,
        observation_height: int,
        observation_width: int,
        device: torch.device | str,
        expected_window_us: int = 20_000,
        count_clip_on: float = 9.0,
        count_clip_off: float = 9.0,
        post_reset_quarantine_packets: int = 0,
    ) -> None:
        self.camera_name = str(camera_name)
        self.num_envs = int(num_envs)
        self.native_height = int(native_height)
        self.native_width = int(native_width)
        self.observation_height = int(observation_height)
        self.observation_width = int(observation_width)
        self.device = torch.device(device)
        self.expected_window_us = int(expected_window_us)
        self.count_clip_on = float(count_clip_on)
        self.count_clip_off = float(count_clip_off)
        self.post_reset_quarantine_packets = int(post_reset_quarantine_packets)

        for name, value in (
            ("num_envs", self.num_envs),
            ("native_height", self.native_height),
            ("native_width", self.native_width),
            ("observation_height", self.observation_height),
            ("observation_width", self.observation_width),
            ("expected_window_us", self.expected_window_us),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if not self.camera_name:
            raise ValueError("camera_name must not be empty.")
        if self.post_reset_quarantine_packets < 0:
            raise ValueError(
                "post_reset_quarantine_packets must be non-negative, got "
                f"{self.post_reset_quarantine_packets}."
            )
        if (
            not math.isfinite(self.count_clip_on)
            or not math.isfinite(self.count_clip_off)
            or self.count_clip_on <= 0.0
            or self.count_clip_off <= 0.0
        ):
            raise ValueError("Fixed event-count normalization clips must be finite and positive.")

        self._counts = torch.zeros(
            (self.num_envs, 2, self.observation_height, self.observation_width),
            dtype=torch.float32,
            device=self.device,
        )
        self._flat_counts = self._counts.view(-1)
        self._log_scales = (
            math.log1p(self.count_clip_on),
            math.log1p(self.count_clip_off),
        )

        self.initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._generation_id = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        self.last_timestamp_us = torch.full(
            (self.num_envs,), -1, dtype=torch.int64, device=self.device
        )
        self.last_capture_id = torch.full(
            (self.num_envs,), -1, dtype=torch.int64, device=self.device
        )

        self._packet_open = False
        self._packet_timestamp_us = -1
        self._packet_capture_id = -1
        self._initialized_before = torch.zeros_like(self.initialized)
        self._seed_mask = torch.ones_like(self.initialized)
        self._quarantine_remaining = torch.full(
            (self.num_envs,),
            self.post_reset_quarantine_packets,
            dtype=torch.int64,
            device=self.device,
        )
        self._quarantine_mask = torch.zeros_like(self.initialized)
        self._last_global_timestamp_us = -1
        self._last_global_capture_id = -1

    @property
    def generation_id(self) -> torch.Tensor:
        """Per-environment episode generation counter (read-only by convention)."""
        return self._generation_id

    def _normalize_env_ids(self, env_ids: torch.Tensor | Sequence[int] | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        raw_ids = torch.as_tensor(env_ids, device=self.device).reshape(-1)
        if raw_ids.numel() == 0:
            return raw_ids.to(dtype=torch.long)
        if raw_ids.dtype == torch.bool or raw_ids.is_floating_point() or raw_ids.is_complex():
            raise TypeError("EVIS environment ids must use an integer dtype.")
        ids = raw_ids.to(dtype=torch.long)
        if ids.numel() and bool(((ids < 0) | (ids >= self.num_envs)).any().item()):
            raise IndexError("EVIS reset received an out-of-range environment id.")
        if ids.numel() != torch.unique(ids).numel():
            raise ValueError("EVIS environment ids must not contain duplicates.")
        return ids

    @torch.no_grad()
    def reseed(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> torch.Tensor:
        """Invalidate sensor history without changing episode generation ids."""
        if self._packet_open:
            raise RuntimeError("Cannot reseed EVIS while a packet is open.")
        ids = self._normalize_env_ids(env_ids)
        if ids.numel() == 0:
            return ids
        self.initialized[ids] = False
        self._quarantine_remaining[ids] = self.post_reset_quarantine_packets
        self.last_timestamp_us[ids] = -1
        self.last_capture_id[ids] = -1
        self._counts[ids] = 0.0
        return ids

    def has_global_time_gap(self, timestamp_us: int) -> bool:
        """Return whether the next capture must re-seed every EVIS reference."""
        timestamp_us = int(timestamp_us)
        return (
            self._last_global_timestamp_us >= 0
            and timestamp_us - self._last_global_timestamp_us > 2 * self.expected_window_us
        )

    def has_global_time_rollback(self, timestamp_us: int) -> bool:
        """Return whether Isaac's global timeline moved backwards."""
        return (
            self._last_global_timestamp_us >= 0
            and int(timestamp_us) < self._last_global_timestamp_us
        )

    @torch.no_grad()
    def reset_global_clock(
        self, env_ids: torch.Tensor | Sequence[int] | None = None
    ) -> torch.Tensor:
        """Reseed selected environments and accept a restarted global timeline."""
        ids = self.reseed(env_ids)
        self._last_global_timestamp_us = -1
        return ids

    @torch.no_grad()
    def begin_packet(self, *, timestamp_us: int, capture_id: int) -> None:
        """Open and clear one render-rate event packet."""
        if self._packet_open:
            raise RuntimeError(
                "EVIS packet already open; end or abort it before beginning another."
            )
        timestamp_us = int(timestamp_us)
        capture_id = int(capture_id)
        if timestamp_us < 0 or capture_id < 0:
            raise ValueError("timestamp_us and capture_id must be non-negative.")
        if timestamp_us <= self._last_global_timestamp_us:
            raise ValueError(
                f"Non-monotonic EVIS timestamp {timestamp_us}; last was "
                f"{self._last_global_timestamp_us}."
            )
        if capture_id <= self._last_global_capture_id:
            raise ValueError(
                f"Duplicate/out-of-order EVIS capture_id {capture_id}; last was "
                f"{self._last_global_capture_id}."
            )

        self._counts.zero_()
        self._packet_timestamp_us = timestamp_us
        self._packet_capture_id = capture_id
        self._initialized_before.copy_(self.initialized)
        self._seed_mask.copy_(~self.initialized)
        self._quarantine_mask.copy_(self.initialized & (self._quarantine_remaining > 0))
        self._packet_open = True

    @torch.no_grad()
    def record(
        self,
        camera_name: str,
        env_ids: torch.Tensor,
        xs: torch.Tensor,
        ys: torch.Tensor,
        ps: torch.Tensor,
        t: float,
    ) -> None:
        """Receive one official ``BatchedMultiCamProcessor`` event callback."""
        if not self._packet_open:
            raise RuntimeError("EVIS called record() outside begin_packet()/end_packet().")
        if str(camera_name) != self.camera_name:
            raise ValueError(
                f"Unexpected EVIS camera {camera_name!r}; expected {self.camera_name!r}."
            )
        tensors = (env_ids, xs, ys, ps)
        if any(not isinstance(value, torch.Tensor) for value in tensors):
            raise TypeError("Official EVIS record inputs must remain torch tensors.")
        if any(value.device != self.device for value in tensors):
            devices = [str(value.device) for value in tensors]
            raise ValueError(f"EVIS event/sink device mismatch: {devices} vs {self.device}.")
        sizes = {int(value.numel()) for value in tensors}
        if len(sizes) != 1:
            raise ValueError("EVIS env/x/y/p arrays must have equal lengths.")
        if not sizes or next(iter(sizes)) == 0:
            return

        event_timestamp_us = int(round(float(t) * 1_000_000.0))
        if event_timestamp_us != self._packet_timestamp_us:
            raise ValueError(
                "EVIS record timestamp does not match the active simulation packet: "
                f"record={event_timestamp_us}, packet={self._packet_timestamp_us}."
            )

        env = env_ids.reshape(-1).to(dtype=torch.long)
        x = xs.reshape(-1).to(dtype=torch.long)
        y = ys.reshape(-1).to(dtype=torch.long)
        polarity = ps.reshape(-1)

        # The first render after reset initializes the EVIS reference.
        keep = ~self._seed_mask[env]
        env = env[keep]
        if env.numel() == 0:
            return
        x = x[keep]
        y = y[keep]
        polarity = polarity[keep]

        channel = (polarity < 0).to(dtype=torch.long)
        x_dst = torch.div(
            (2 * x + 1) * self.observation_width,
            2 * self.native_width,
            rounding_mode="floor",
        ).clamp_(0, self.observation_width - 1)
        y_dst = torch.div(
            (2 * y + 1) * self.observation_height,
            2 * self.native_height,
            rounding_mode="floor",
        ).clamp_(0, self.observation_height - 1)
        flat_index = (
            (env * 2 + channel) * self.observation_height + y_dst
        ) * self.observation_width + x_dst
        self._flat_counts.scatter_add_(
            0,
            flat_index,
            torch.ones(flat_index.shape, dtype=self._counts.dtype, device=self.device),
        )

    @torch.no_grad()
    def end_packet(self) -> EventPacketBatch:
        """Close the active packet and return the policy observation metadata."""
        if not self._packet_open:
            raise RuntimeError("No EVIS packet is open.")

        timestamp_us = self._packet_timestamp_us
        capture_id = self._packet_capture_id
        timestamp = torch.full(
            (self.num_envs, 1), timestamp_us, dtype=torch.int64, device=self.device
        )
        capture = torch.full((self.num_envs, 1), capture_id, dtype=torch.int64, device=self.device)
        previous = self.last_timestamp_us.view(-1, 1)
        window_dt = torch.where(
            self._initialized_before.view(-1, 1),
            timestamp - previous,
            torch.zeros_like(timestamp),
        )
        long_gap = self._initialized_before.view(-1, 1) & (window_dt > 2 * self.expected_window_us)
        invalid = self._seed_mask.view(-1, 1) | self._quarantine_mask.view(-1, 1) | long_gap
        invalid_ids = torch.where(invalid.squeeze(-1))[0]
        self._counts[invalid_ids] = 0.0
        window_dt[invalid_ids] = 0

        quarantine_ids = torch.where(self._quarantine_mask)[0]
        if quarantine_ids.numel() > 0:
            self._quarantine_remaining[quarantine_ids] -= 1

        valid = ~invalid
        on_count = self._counts[:, 0].sum(dim=(1, 2), keepdim=False).view(-1, 1)
        off_count = self._counts[:, 1].sum(dim=(1, 2), keepdim=False).view(-1, 1)
        density = (
            (on_count + off_count) / float(self.native_height * self.native_width)
        ).clamp_max_(1.0)
        observation = torch.log1p(self._counts)
        for channel, log_scale in enumerate(self._log_scales):
            observation[:, channel].clamp_(max=log_scale).div_(log_scale)

        self.initialized.fill_(True)
        self.last_timestamp_us.fill_(timestamp_us)
        self.last_capture_id.fill_(capture_id)
        self._last_global_timestamp_us = timestamp_us
        self._last_global_capture_id = capture_id
        self._packet_open = False

        packet = EventPacketBatch(
            observation=observation,
            valid=valid,
            is_new=valid.clone(),
            timestamp_us=timestamp,
            window_start_us=timestamp - window_dt,
            window_dt_us=window_dt,
            capture_id=capture,
            generation_id=self._generation_id.view(-1, 1).clone(),
            on_count=on_count,
            off_count=off_count,
            density=density,
        )
        packet.validate(
            self.num_envs,
            channels=2,
            height=self.observation_height,
            width=self.observation_width,
        )
        return packet

    def abort_packet(self) -> None:
        """Discard a packet after an upstream EVIS exception."""
        self._counts.zero_()
        self._quarantine_mask.zero_()
        self._packet_open = False
        self._packet_timestamp_us = -1
        self._packet_capture_id = -1

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> torch.Tensor:
        """Reset only selected policy-side state and return normalized ids."""
        if self._packet_open:
            raise RuntimeError("Cannot reset EVIS while a packet is open.")
        ids = self._normalize_env_ids(env_ids)
        if ids.numel() == 0:
            return ids
        self._generation_id[ids] += 1
        self.initialized[ids] = False
        self._quarantine_remaining[ids] = self.post_reset_quarantine_packets
        self.last_timestamp_us[ids] = -1
        self.last_capture_id[ids] = -1
        self._counts[ids] = 0.0
        return ids
