"""Process tiled HDR frames with EVIS."""

from __future__ import annotations

import dataclasses
import inspect
import math
from collections.abc import Sequence

import torch


from ..base import EventBackend

from ..types import EventPacketBatch

from .sink import EvisGpuEventSink


HDR_ANNOTATOR = "HdrColor"


def _load_official_evis_classes():
    """Import upstream classes lazily so pure-Torch sink use needs no Isaac Sim."""
    try:
        from dvs_gen.dvs import BatchedMultiCamProcessor, DVSNoiseModel
        from dvs_gen.sensors import DVSCamera
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Official EVIS is unavailable. Install the pinned dvs_gen repository "
            "into the exact Isaac Lab Python environment with --no-deps."
        ) from exc
    return DVSCamera, BatchedMultiCamProcessor, DVSNoiseModel


def _assert_constructor_api(dvs_camera_cls, processor_cls, noise_model_cls) -> None:
    """Check the pinned EVIS constructor signature."""
    dvs_params = inspect.signature(dvs_camera_cls.__init__).parameters
    required_dvs = {
        "self",
        "scene",
        "names",
        "recorder",
        "processors",
        "enable_warp",
        "event_source",
    }
    missing_dvs = sorted(required_dvs.difference(dvs_params))
    if missing_dvs:
        raise RuntimeError(
            "Pinned EVIS API drift in DVSCamera.__init__; missing parameters: "
            + ", ".join(missing_dvs)
        )
    proc_params = inspect.signature(processor_cls.__init__).parameters
    required_proc = {"self", "recorder", "camera_name", "threshold", "noise"}
    missing_proc = sorted(required_proc.difference(proc_params))
    if missing_proc:
        raise RuntimeError(
            "Pinned EVIS API drift in BatchedMultiCamProcessor.__init__; "
            "missing parameters: " + ", ".join(missing_proc)
        )
    if not callable(getattr(processor_cls, "__call__", None)):
        raise RuntimeError("Pinned EVIS API drift: processor.__call__ is missing.")
    if not callable(getattr(processor_cls, "reset_envs", None)):
        raise RuntimeError("Pinned EVIS API drift: processor.reset_envs is missing.")
    noise_params = inspect.signature(noise_model_cls.__init__).parameters
    required_noise = {"self", "cfg", "threshold"}
    missing_noise = sorted(required_noise.difference(noise_params))
    if missing_noise:
        raise RuntimeError(
            "Pinned EVIS API drift in DVSNoiseModel.__init__; missing parameters: "
            + ", ".join(missing_noise)
        )


def _assert_runtime_api(dvs, camera_name: str) -> None:
    """Assert the exact runtime hooks needed for a no-HDF5 output substitution."""
    if not callable(getattr(dvs, "process", None)):
        raise RuntimeError("Pinned EVIS API drift: DVSCamera.process is missing.")
    if not callable(getattr(dvs, "reset", None)):
        raise RuntimeError("Pinned EVIS API drift: DVSCamera.reset is missing.")
    if not hasattr(dvs, "recorder"):
        raise RuntimeError("Pinned EVIS API drift: DVSCamera.recorder is missing.")
    procs = getattr(dvs, "procs", None)
    if not isinstance(procs, (list, tuple)) or len(procs) != 1:
        raise RuntimeError("Official online backend requires exactly one EVIS processor/camera.")
    proc = procs[0]
    if not callable(proc) or not hasattr(proc, "recorder"):
        raise RuntimeError("Pinned EVIS API drift: processor must be callable and expose recorder.")
    if not callable(getattr(proc, "reset_envs", None)):
        raise RuntimeError("Pinned EVIS API drift: processor.reset_envs is missing.")
    names = list(getattr(dvs, "names", []))
    if names != [camera_name]:
        raise RuntimeError(
            f"EVIS camera binding mismatch: expected {[camera_name]!r}, got {names!r}."
        )


def _set_rtx_antialiasing() -> None:
    """Apply the non-temporal RTX setting required by the EVIS pipeline."""
    antialiasing = "Off"
    try:
        import omni.replicator.core as rep

        rep.settings.set_render_rtx_realtime(antialiasing=str(antialiasing))
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            f"Unable to set RTX antialiasing={antialiasing!r} for official EVIS."
        ) from exc
    print(
        f"[OfficialEVIS] RTX antialiasing={antialiasing} (temporal accumulation disabled)",
        flush=True,
    )


def _require_hdr_frame_output(
    scene,
    camera_name: str,
    *,
    transport_name: str,
    num_envs: int,
    native_height: int,
    native_width: int,
    device: torch.device,
) -> None:
    """Validate HdrColor only after a simulation step has rendered a frame."""
    sensor = scene[camera_name]
    frame = getattr(getattr(sensor, "data", None), "output", {}).get(HDR_ANNOTATOR)
    if not isinstance(frame, torch.Tensor):
        raise RuntimeError(f"{transport_name} EVIS transport did not create an HdrColor tensor.")
    expected_shape = (int(num_envs), int(native_height), int(native_width), 4)
    if tuple(frame.shape) != expected_shape:
        raise ValueError(
            f"{transport_name} HdrColor shape mismatch: "
            f"expected={expected_shape}, got={tuple(frame.shape)}."
        )
    if frame.dtype != torch.float32:
        raise TypeError(
            f"{transport_name} HdrColor must remain float32 linear radiance, got {frame.dtype}."
        )
    if frame.device != device:
        raise ValueError(
            f"{transport_name} HdrColor/device mismatch: frame={frame.device}, expected={device}."
        )


class OfficialEvisCameraBackend(EventBackend):
    """Drive one official EVIS camera and return two-channel online packets."""

    def __init__(
        self,
        *,
        scene,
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
        self.scene = scene
        self.camera_name = str(camera_name)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self._closed = False
        self._next_capture_id = 0
        self._hdr_frame_validated = False
        self._native_height = int(native_height)
        self._native_width = int(native_width)

        try:
            sensor_cfg = scene[self.camera_name].cfg
        except Exception as exc:
            raise ValueError(f"Scene has no camera sensor named {self.camera_name!r}.") from exc
        if getattr(sensor_cfg, "event_source", None) != "hdr":
            raise ValueError("Official EVIS online training requires event_source='hdr'.")
        threshold = float(getattr(sensor_cfg, "threshold", float("nan")))
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("Official EVIS contrast threshold must be finite and positive.")
        if bool(getattr(sensor_cfg, "enable_warp", True)):
            raise ValueError("Set enable_warp=False for the render-rate EVIS training path.")
        noise_cfg = getattr(sensor_cfg, "noise", None)
        if noise_cfg is None:
            raise ValueError("Formal EVIS training requires the fixed sensor-noise config.")
        if not dataclasses.is_dataclass(noise_cfg):
            raise TypeError(
                "Official EVIS sensor noise must be an upstream DVSNoiseCfg "
                f"dataclass, got {type(noise_cfg)!r}."
            )
        noise_config = dataclasses.asdict(noise_cfg)
        if getattr(sensor_cfg, "motion_blur", None) is not None:
            raise ValueError("Official EVIS motion blur is not supported by the render-rate path.")
        cfg_height = int(getattr(sensor_cfg, "height", -1))
        cfg_width = int(getattr(sensor_cfg, "width", -1))
        if (cfg_height, cfg_width) != (int(native_height), int(native_width)):
            raise ValueError(
                "EVIS camera/native shape mismatch: "
                f"cfg={(cfg_height, cfg_width)}, requested={(native_height, native_width)}."
            )
        _set_rtx_antialiasing()
        print(
            "[OfficialEVIS] Selected transport=tiled; "
            "deferring HdrColor tensor validation until the first rendered capture",
            flush=True,
        )

        self.sink = EvisGpuEventSink(
            camera_name=f"DVS/{self.camera_name}",
            num_envs=self.num_envs,
            native_height=native_height,
            native_width=native_width,
            observation_height=observation_height,
            observation_width=observation_width,
            device=self.device,
            expected_window_us=expected_window_us,
            count_clip_on=count_clip_on,
            count_clip_off=count_clip_off,
            post_reset_quarantine_packets=post_reset_quarantine_packets,
        )

        dvs_camera_cls, processor_cls, noise_model_cls = _load_official_evis_classes()
        _assert_constructor_api(dvs_camera_cls, processor_cls, noise_model_cls)
        noise_model = noise_model_cls(noise_cfg, threshold)
        processor = processor_cls(
            recorder=self.sink,
            camera_name=f"DVS/{self.camera_name}",
            threshold=threshold,
            noise=noise_model,
        )
        self.dvs = dvs_camera_cls(
            scene=scene,
            names=[self.camera_name],
            recorder=self.sink,
            processors=[processor],
            enable_warp=False,
            event_source="hdr",
        )
        _assert_runtime_api(self.dvs, self.camera_name)
        if self.dvs.recorder is not self.sink or any(
            proc.recorder is not self.sink for proc in self.dvs.procs
        ):
            raise RuntimeError("Failed to bind the GPU event sink to every EVIS processor.")
        processor_noise_enabled = [proc.noise is not None for proc in self.dvs.procs]
        if processor_noise_enabled != [True]:
            raise RuntimeError(
                "EVIS noise construction mismatch: "
                f"camera_cfg=True, processors={processor_noise_enabled}."
            )
        print(
            f"[OfficialEVIS] sensor noise enabled config={noise_config}",
            flush=True,
        )

    @property
    def generation_id(self) -> torch.Tensor:
        return self.sink.generation_id

    @torch.no_grad()
    def capture(self, sim_time_s: float) -> EventPacketBatch:
        """Process the current rendered frame at the real simulator timestamp."""
        if self._closed:
            raise RuntimeError("Cannot capture from a closed EVIS backend.")
        sim_time_s = float(sim_time_s)
        if not math.isfinite(sim_time_s):
            raise ValueError(f"sim_time_s must be finite, got {sim_time_s!r}.")
        timestamp_us = int(round(sim_time_s * 1_000_000.0))
        capture_id = self._next_capture_id
        validate_first_frame = not self._hdr_frame_validated
        if validate_first_frame:
            print(
                "[OfficialEVIS] Processing first rendered HdrColor frame "
                "through the official EVIS processor...",
                flush=True,
            )
        if self.sink.has_global_time_rollback(timestamp_us):
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            self.dvs.reset(ids)
            self.sink.reset_global_clock(ids)
        elif self.sink.has_global_time_gap(timestamp_us):
            # A gap in simulation time invalidates the event reference.
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            self.dvs.reset(ids)
            self.sink.reseed(ids)
        self.sink.begin_packet(timestamp_us=timestamp_us, capture_id=capture_id)
        try:
            self.dvs.process(sim_time_s)
            if validate_first_frame:
                _require_hdr_frame_output(
                    self.scene,
                    self.camera_name,
                    transport_name="tiled",
                    num_envs=self.num_envs,
                    native_height=self._native_height,
                    native_width=self._native_width,
                    device=self.device,
                )
                self._hdr_frame_validated = True
                print(
                    "[OfficialEVIS] First rendered HdrColor frame processed: "
                    f"shape=({self.num_envs}, {self._native_height}, "
                    f"{self._native_width}, 4), device={self.device}",
                    flush=True,
                )
            packet = self.sink.end_packet()
        except Exception:
            self.sink.abort_packet()
            raise
        self._next_capture_id += 1
        return packet

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        """Reset the same selected environments in official EVIS and the sink."""
        if self._closed:
            raise RuntimeError("Cannot reset a closed EVIS backend.")
        ids = self.sink._normalize_env_ids(env_ids)
        if ids.numel() == 0:
            return
        self.dvs.reset(ids)
        self.sink.reset(ids)

    def close(self) -> None:
        """Release the in-memory adapter without flushing an HDF5 recorder."""
        if self._closed:
            return
        self.sink.abort_packet()
        self._closed = True
