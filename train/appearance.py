"""Deterministic, geometry-independent appearance randomization helpers."""

from __future__ import annotations

import colorsys
import hashlib
from collections.abc import Mapping, Sequence

import numpy as np


_GOLDEN_RATIO_CONJUGATE = 0.6180339887498949
_HUE_FAMILIES = {
    "neutral": ((0.0, 1.0),),
    "warm": ((0.0, 0.16), (0.92, 1.0)),
    "cool": ((0.28, 0.72),),
    "accent": ((0.10, 0.18), (0.55, 0.70), (0.78, 0.92)),
}
_NEUTRAL_SATURATION_RANGE = (0.06, 0.20)


def _stable_seed(*parts: object) -> int:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little", signed=False)


def _as_color(value: Sequence[float], label: str) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"{label} must contain exactly three RGB values, got {value}")
    color = tuple(float(channel) for channel in value)
    if not all(np.isfinite(color)) or not all(0.0 <= channel <= 1.0 for channel in color):
        raise ValueError(f"{label} must be finite and within [0, 1], got {color}")
    return color


def _as_range(value: Sequence[float], label: str) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"{label} must be [min, max], got {value}")
    low, high = float(value[0]), float(value[1])
    if not np.isfinite(low) or not np.isfinite(high) or low < 0.0 or high > 1.0 or low > high:
        raise ValueError(f"{label} must satisfy 0 <= min <= max <= 1, got {value}")
    return low, high


def color_luminance(color: Sequence[float]) -> float:
    r, g, b = _as_color(color, "color")
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def color_distance(first: Sequence[float], second: Sequence[float]) -> float:
    lhs = np.asarray(_as_color(first, "first color"), dtype=np.float64)
    rhs = np.asarray(_as_color(second, "second color"), dtype=np.float64)
    return float(np.linalg.norm(lhs - rhs))


def _stratified_labels(
    count: int,
    names: Sequence[str],
    probabilities: Sequence[float],
    rng: np.random.Generator,
) -> list[str]:
    """Draw low-variance category counts, then shuffle their assignment."""
    count = max(int(count), 0)
    labels = tuple(str(name) for name in names)
    weights = np.asarray(probabilities, dtype=np.float64)
    if not labels or len(labels) != len(weights):
        raise ValueError("names and probabilities must be non-empty and have equal length")
    if not np.isfinite(weights).all() or bool((weights < 0.0).any()):
        raise ValueError(f"probabilities must be finite and non-negative, got {probabilities}")
    weight_sum = float(weights.sum())
    if weight_sum <= 0.0:
        raise ValueError("at least one probability must be positive")
    if count == 0:
        return []

    cumulative = np.cumsum(weights / weight_sum)
    positions = (np.arange(count, dtype=np.float64) + float(rng.random())) / count
    category_indices = np.searchsorted(cumulative, positions, side="right")
    category_indices = np.minimum(category_indices, len(labels) - 1)
    result = [labels[int(index)] for index in category_indices]
    permutation = rng.permutation(count)
    return [result[int(index)] for index in permutation]


def assign_points_to_obstacle_bounds(
    points_xy: np.ndarray,
    bounds_xyxy: np.ndarray,
    *,
    epsilon: float,
    chunk_size: int = 8192,
) -> np.ndarray:
    """Assign each XY point to a containing rectangle, or the nearest rectangle."""
    points = np.asarray(points_xy, dtype=np.float64)
    bounds = np.asarray(bounds_xyxy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points_xy must have shape [N, 2], got {points.shape}")
    if bounds.ndim != 2 or bounds.shape[1] != 4:
        raise ValueError(f"bounds_xyxy must have shape [M, 4], got {bounds.shape}")
    if bounds.shape[0] == 0 and points.shape[0] > 0:
        raise ValueError("Cannot assign raised terrain faces without obstacle bounds")
    if epsilon < 0.0:
        raise ValueError(f"epsilon must be non-negative, got {epsilon}")

    assignments = np.empty(points.shape[0], dtype=np.int64)
    for start in range(0, points.shape[0], max(int(chunk_size), 1)):
        stop = min(start + max(int(chunk_size), 1), points.shape[0])
        chunk = points[start:stop]
        x = chunk[:, 0:1]
        y = chunk[:, 1:2]
        inside = (
            (x >= bounds[None, :, 0] - epsilon)
            & (x <= bounds[None, :, 2] + epsilon)
            & (y >= bounds[None, :, 1] - epsilon)
            & (y <= bounds[None, :, 3] + epsilon)
        )
        matched = inside.any(axis=1)
        chunk_assignments = inside.argmax(axis=1).astype(np.int64)

        if not matched.all():
            missing = ~matched
            missing_x = x[missing]
            missing_y = y[missing]
            dx = np.maximum(
                np.maximum(bounds[None, :, 0] - missing_x, 0.0),
                missing_x - bounds[None, :, 2],
            )
            dy = np.maximum(
                np.maximum(bounds[None, :, 1] - missing_y, 0.0),
                missing_y - bounds[None, :, 3],
            )
            chunk_assignments[missing] = np.argmin(dx * dx + dy * dy, axis=1)

        assignments[start:stop] = chunk_assignments
    return assignments


class AppearanceColorSampler:
    """Generate reproducible floor and per-obstacle colors without global RNG use."""

    def __init__(
        self,
        *,
        seed: int,
        stage_name: str,
        profiles: Mapping[str, Mapping[str, object]],
        family_probabilities: Mapping[str, float],
    ) -> None:
        self.seed = int(seed)
        self.stage_name = str(stage_name)
        self.profiles = profiles
        family_names = []
        probabilities = []
        for name, probability in family_probabilities.items():
            if name not in _HUE_FAMILIES:
                raise ValueError(f"Unknown appearance color family '{name}'")
            value = float(probability)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"Appearance color family '{name}' probability must be "
                    f"finite and non-negative, got {probability!r}"
                )
            if value > 0.0:
                family_names.append(name)
                probabilities.append(value)
        probability_sum = sum(probabilities)
        if probability_sum <= 0.0:
            raise ValueError("At least one appearance color family must have positive probability")
        self.family_names = tuple(family_names)
        self.family_probabilities = np.asarray(probabilities, dtype=np.float64) / probability_sum

    def _rng(self, *namespace: object) -> np.random.Generator:
        return np.random.default_rng(_stable_seed(self.seed, self.stage_name, *namespace))

    def _profile(self, name: str) -> Mapping[str, object]:
        profile = self.profiles.get(name)
        if profile is None:
            raise ValueError(f"Unknown appearance color profile '{name}'")
        return profile

    @staticmethod
    def _hue_from_family(family: str, phase: float) -> float:
        ranges = _HUE_FAMILIES[family]
        lengths = np.asarray([high - low for low, high in ranges], dtype=np.float64)
        scaled = (phase % 1.0) * float(lengths.sum())
        for (low, _), length in zip(ranges, lengths):
            if scaled <= length:
                return float(low + scaled)
            scaled -= float(length)
        return float(ranges[-1][1]) % 1.0

    def sample_floor_color(
        self,
        profile_name: str,
        fixed_color: Sequence[float],
    ) -> tuple[float, float, float]:
        if profile_name == "fixed":
            return _as_color(fixed_color, "fixed floor color")

        profile = self._profile(profile_name)
        saturation_range = _as_range(profile["floor_saturation_range"], "floor_saturation_range")
        value_range = _as_range(profile["floor_value_range"], "floor_value_range")
        rng = self._rng("floor", profile_name)
        hue = float(rng.random())
        saturation = float(rng.uniform(*saturation_range))
        value = float(rng.uniform(*value_range))
        return tuple(float(channel) for channel in colorsys.hsv_to_rgb(hue, saturation, value))

    def sample_obstacle_colors(
        self,
        count: int,
        *,
        namespace: str,
        profile_name: str,
        floor_color: Sequence[float],
        fixed_color: Sequence[float],
        low_contrast_probability: float,
    ) -> list[tuple[float, float, float]]:
        count = int(count)
        if count < 0:
            raise ValueError(f"Obstacle color count must be non-negative, got {count}")
        if count == 0:
            return []
        if profile_name == "fixed":
            return [_as_color(fixed_color, f"fixed {namespace} obstacle color")] * count

        profile = self._profile(profile_name)
        saturation_range = _as_range(
            profile["obstacle_saturation_range"], "obstacle_saturation_range"
        )
        value_range = _as_range(profile["obstacle_value_range"], "obstacle_value_range")
        normal_luma_gap = float(profile["min_luminance_gap"])
        normal_rgb_distance = float(profile["min_rgb_distance"])
        low_luma_gap = float(profile["low_contrast_min_luminance_gap"])
        low_rgb_distance = float(profile["low_contrast_min_rgb_distance"])
        low_probability = float(low_contrast_probability)
        if not np.isfinite(low_probability) or not 0.0 <= low_probability <= 1.0:
            raise ValueError(
                "low_contrast_probability must be finite and within [0, 1], "
                f"got {low_contrast_probability!r}"
            )
        floor = _as_color(floor_color, "floor color")
        floor_luminance = color_luminance(floor)
        base_phase = float(self._rng(namespace, profile_name, "phase").random())

        family_labels = _stratified_labels(
            count,
            self.family_names,
            self.family_probabilities,
            self._rng(namespace, profile_name, "family_allocation"),
        )
        contrast_labels = _stratified_labels(
            count,
            ("normal", "low"),
            (1.0 - low_probability, low_probability),
            self._rng(namespace, profile_name, "contrast_allocation"),
        )
        preferred_sides = [""] * count
        for contrast_label in ("normal", "low"):
            indices = [
                index
                for index, assigned_label in enumerate(contrast_labels)
                if assigned_label == contrast_label
            ]
            side_labels = _stratified_labels(
                len(indices),
                ("dark", "bright"),
                (0.5, 0.5),
                self._rng(namespace, profile_name, contrast_label, "side_allocation"),
            )
            for index, side_label in zip(indices, side_labels):
                preferred_sides[index] = side_label

        colors = []
        for index in range(count):
            rng = self._rng(namespace, profile_name, index)
            family = family_labels[index]
            contrast_label = contrast_labels[index]
            preferred_side = preferred_sides[index]
            selected = None
            attempted_sides = (
                preferred_side,
                "bright" if preferred_side == "dark" else "dark",
            )

            for side_offset, side in enumerate(attempted_sides):
                for attempt in range(256):
                    sample_index = side_offset * 256 + attempt
                    phase = (
                        base_phase
                        + index * _GOLDEN_RATIO_CONJUGATE
                        + sample_index * (1.0 - _GOLDEN_RATIO_CONJUGATE)
                        + float(rng.uniform(-0.025, 0.025))
                    ) % 1.0
                    hue = self._hue_from_family(family, phase)
                    sat_low, sat_high = saturation_range
                    if family == "neutral":
                        sat_low, sat_high = _NEUTRAL_SATURATION_RANGE
                    elif family == "accent":
                        sat_low = min(max(sat_low, 0.25), sat_high)
                    saturation = (
                        float(rng.uniform(sat_low, sat_high)) if sat_high > sat_low else sat_low
                    )
                    value = float(rng.uniform(*value_range))
                    candidate = tuple(
                        float(channel) for channel in colorsys.hsv_to_rgb(hue, saturation, value)
                    )
                    signed_luminance_gap = color_luminance(candidate) - floor_luminance
                    if side == "dark" and signed_luminance_gap >= 0.0:
                        continue
                    if side == "bright" and signed_luminance_gap <= 0.0:
                        continue
                    luminance_gap = abs(signed_luminance_gap)
                    rgb_distance = color_distance(candidate, floor)

                    if contrast_label == "low":
                        accepted = (
                            low_luma_gap <= luminance_gap < normal_luma_gap
                            and rgb_distance >= low_rgb_distance
                        )
                    else:
                        accepted = (
                            luminance_gap >= normal_luma_gap and rgb_distance >= normal_rgb_distance
                        )
                    if accepted:
                        selected = candidate
                        break
                if selected is not None:
                    break

            if selected is None:
                raise RuntimeError(
                    f"Unable to sample a valid {namespace} obstacle color for index {index} "
                    f"with profile='{profile_name}', family='{family}', "
                    f"contrast='{contrast_label}', floor={floor}"
                )
            colors.append(selected)

        return colors


def select_floor_style(cfg, seed):
    if not cfg.enabled:
        return "matte"
    weights = np.array(list(cfg.styles.values()), dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Floor style weights must be finite, nonnegative and have positive sum")
    rng = np.random.default_rng(_stable_seed("style", seed))
    return str(rng.choice(list(cfg.styles), p=weights / weights.sum()))


def floor_gain(xy, style, seed, cfg):
    """Evaluate a fixed ground texture in world metres, independently of mesh order."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, np.pi)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    coords = xy @ rotation + rng.uniform(0, 10, size=2)
    values = rng.uniform(-1, 1, size=(251, 251))

    def smooth_field(scale, offset):
        uv = coords / scale + offset
        cells = np.floor(uv).astype(np.int64)
        t = uv - cells
        tx, ty = (t * t * (3 - 2 * t)).T
        x, y = cells.T
        size = len(values)
        lower = (1 - tx) * values[x % size, y % size] + tx * values[(x + 1) % size, y % size]
        upper = (1 - tx) * values[x % size, (y + 1) % size] + tx * values[
            (x + 1) % size, (y + 1) % size
        ]
        return (1 - ty) * lower + ty * upper

    broad = smooth_field(rng.uniform(1.2, 3.0), 0)
    detail = smooth_field(rng.uniform(0.35, 0.8), 53)
    if style == "tile":
        tile_size = rng.uniform(0.45, 0.95, size=2)
        uv = coords / tile_size
        seam = np.min(np.abs(uv - np.rint(uv)) * tile_size, axis=1)
        x, y = np.floor(uv).astype(np.int64).T % len(values)
        gain = 1 + 0.045 * values[x, y] - (0.12 + 0.10 * broad) * np.exp(-((seam / 0.045) ** 2))
    elif style == "patchy":
        gain = 1 + 0.17 * broad + 0.08 * detail
    elif style == "concrete":
        gain = 1 + 0.09 * broad + 0.06 * smooth_field(0.18, 82)
    elif style == "asphalt":
        gain = 0.78 + 0.07 * detail + 0.13 * smooth_field(0.12, 32)
    elif style == "worn":
        gain = 1 - 0.23 * np.maximum(0, broad + detail) + 0.05 * detail
    elif style in ("marking", "mixed"):
        period = rng.uniform(2.5, 5.0)
        stripe = np.abs((coords[:, 0] / period + 0.5) % 1 - 0.5) * period < 0.10
        gain = 1 + 0.30 * stripe * np.clip(0.7 + detail, 0, 1)
        if style == "mixed":
            gain += 0.15 * broad + 0.09 * detail + 0.06 * smooth_field(0.15, 25)
    else:
        raise ValueError(f"Unknown floor style {style}")
    light = cfg.local_illumination
    if light.enabled and rng.random() < light.probability:
        gain *= 1 + 0.25 * smooth_field(rng.uniform(3, 7), 123)
    return np.clip(gain, *cfg.gain_range)
