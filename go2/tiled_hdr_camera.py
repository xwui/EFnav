"""Tiled linear HDR camera for EVIS."""

from __future__ import annotations

from typing import Any

import torch

from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.utils import configclass


HDR_ANNOTATOR = "HdrColor"


class TiledHdrCamera(TiledCamera):
    """A :class:`TiledCamera` with a float32 RGBA ``HdrColor`` output."""

    def _create_buffers(self):
        super()._create_buffers()

        if HDR_ANNOTATOR not in self.cfg.data_types:
            return
        if HDR_ANNOTATOR in self._data.output:
            return

        self._data.output[HDR_ANNOTATOR] = torch.zeros(
            (self._view.count, self.cfg.height, self.cfg.width, 4),
            device=self.device,
            dtype=torch.float32,
        ).contiguous()


@configclass
class TiledHdrCameraCfg(TiledCameraCfg):
    """Configuration that instantiates :class:`TiledHdrCamera`."""

    class_type: type = TiledHdrCamera


@configclass
class TiledEvisCameraCfg(TiledHdrCameraCfg):
    """Camera metadata for the EVIS processor."""

    threshold: float = 0.15
    event_source: str = "hdr"
    enable_warp: bool = False
    gui_preview: bool = False
    noise: Any = None
    motion_blur: Any = None
