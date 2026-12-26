import math
import time

import numpy as np
from isaaclab.terrains.height_field.utils import height_field_to_mesh


_LAST_STATIC_OBS_BOUNDS: list[list[float]] = []


def clear_static_obs_bounds() -> None:
    """Clear the module-level cache before creating a new terrain."""
    global _LAST_STATIC_OBS_BOUNDS
    _LAST_STATIC_OBS_BOUNDS = []


def get_static_obs_bounds() -> list[list[float]]:
    """Return the most recently generated static obstacle bounds in world XYXY."""
    return _LAST_STATIC_OBS_BOUNDS


def _point_to_rect_distance_xy(point_xy, rect_xyxy) -> float:
    dx = max(rect_xyxy[0] - point_xy[0], 0.0, point_xy[0] - rect_xyxy[2])
    dy = max(rect_xyxy[1] - point_xy[1], 0.0, point_xy[1] - rect_xyxy[3])
    return math.hypot(dx, dy)


def _rect_to_rect_distance_xy(rect_a_xyxy, rect_b_xyxy) -> float:
    dx = max(rect_b_xyxy[0] - rect_a_xyxy[2], 0.0, rect_a_xyxy[0] - rect_b_xyxy[2])
    dy = max(rect_b_xyxy[1] - rect_a_xyxy[3], 0.0, rect_a_xyxy[1] - rect_b_xyxy[3])
    return math.hypot(dx, dy)


def _compute_subterrain_world_offset(cfg, width_pixels: int, length_pixels: int):
    dec_border_pix = 0
    if hasattr(cfg, "border_width") and cfg.border_width > 0:
        dec_border_pix = int(cfg.border_width / cfg.horizontal_scale) + 1
    dec_border_m = dec_border_pix * cfg.horizontal_scale
    original_size_x = (width_pixels + 2 * dec_border_pix - 1) * cfg.horizontal_scale
    original_size_y = (length_pixels + 2 * dec_border_pix - 1) * cfg.horizontal_scale
    offset_x = dec_border_m - 0.5 * original_size_x
    offset_y = dec_border_m - 0.5 * original_size_y
    return offset_x, offset_y, dec_border_pix, dec_border_m, original_size_x, original_size_y


def _local_rect_to_world_xyxy(local_rect_xyxy, offset_x: float, offset_y: float) -> list[float]:
    return [
        local_rect_xyxy[0] + offset_x,
        local_rect_xyxy[1] + offset_y,
        local_rect_xyxy[2] + offset_x,
        local_rect_xyxy[3] + offset_y,
    ]


def _world_point_to_local_xy(world_xy, offset_x: float, offset_y: float) -> list[float]:
    return [world_xy[0] - offset_x, world_xy[1] - offset_y]


def _compute_min_rect_gap(rects_xyxy) -> float | None:
    if len(rects_xyxy) < 2:
        return None

    min_gap = float("inf")
    for idx, rect_a in enumerate(rects_xyxy[:-1]):
        for rect_b in rects_xyxy[idx + 1 :]:
            min_gap = min(min_gap, _rect_to_rect_distance_xy(rect_a, rect_b))
    return min_gap


@height_field_to_mesh
def uniform_discrete_obstacles_terrain(difficulty: float, cfg) -> np.ndarray:
    del difficulty
    timeout_s = 0.2

    np.random.seed(cfg.seed)

    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    obs_height_min = cfg.obstacle_height_range[0]
    obs_height_max = cfg.obstacle_height_range[1]
    obs_width_min = cfg.obstacle_width_range[0]
    obs_width_max = cfg.obstacle_width_range[1]
    platform_width = int(cfg.platform_width / cfg.horizontal_scale)
    border_pixels = 0
    if hasattr(cfg, "border_width") and cfg.border_width > 0:
        border_pixels = int(cfg.border_width / cfg.horizontal_scale)

    hf_raw = np.zeros((width_pixels, length_pixels))
    obs_dist = float(cfg.obstacles_distance)
    stop_sampling = False

    offset_x, offset_y, dec_border_pix, dec_border_m, original_size_x, original_size_y = (
        _compute_subterrain_world_offset(cfg, width_pixels, length_pixels)
    )

    print(
        f"[terrain.py] sub_size=({cfg.size[0]:.1f}, {cfg.size[1]:.1f}), "
        f"dec_border_pix={dec_border_pix}, dec_border_m={dec_border_m:.1f}, "
        f"original_size=({original_size_x:.1f}, {original_size_y:.1f}), "
        f"offset=({offset_x:.2f}, {offset_y:.2f})"
    )

    x1 = (width_pixels - platform_width) // 2
    x2 = (width_pixels + platform_width) // 2
    y1 = (length_pixels - platform_width) // 2
    y2 = (length_pixels + platform_width) // 2
    platform_rect_local = None
    if platform_width > 0:
        platform_rect_local = (
            x1 * cfg.horizontal_scale,
            y1 * cfg.horizontal_scale,
            x2 * cfg.horizontal_scale,
            y2 * cfg.horizontal_scale,
        )

    avoid_positions_are_world = getattr(cfg, "avoid_positions_are_world", True)
    avoid_points_local = []
    for pos in cfg.avoid_positions:
        xy = [float(pos[0]), float(pos[1])]
        if avoid_positions_are_world:
            xy = _world_point_to_local_xy(xy, offset_x, offset_y)
        avoid_points_local.append(xy)

    if avoid_points_local:
        print(
            f"[terrain.py] avoid_positions={len(avoid_points_local)} "
            f"mode={'world' if avoid_positions_are_world else 'local'} "
            f"first_local={[round(v, 2) for v in avoid_points_local[0]]}"
        )

    placed_rects_local = []
    placed_count = 0
    for _ in range(cfg.num_obstacles):
        height = max(1, int(np.random.uniform(obs_height_min, obs_height_max) / cfg.vertical_scale))
        width = max(1, int(np.random.uniform(obs_width_min, obs_width_max) / cfg.horizontal_scale))
        length = max(1, int(np.random.uniform(obs_width_min, obs_width_max) / cfg.horizontal_scale))

        x_start_max = width_pixels - border_pixels - width
        y_start_max = length_pixels - border_pixels - length
        if x_start_max < border_pixels or y_start_max < border_pixels:
            print(
                f"[terrain.py WARN] obstacle footprint too large for free area: "
                f"width={width}, length={length}, border={border_pixels}"
            )
            stop_sampling = True
            break

        obs_x_range = np.arange(border_pixels, x_start_max + 1, 4)
        obs_y_range = np.arange(border_pixels, y_start_max + 1, 4)
        if obs_x_range.size == 0 or obs_y_range.size == 0:
            print(
                f"[terrain.py WARN] no valid sampling range: "
                f"x={obs_x_range.size}, y={obs_y_range.size}, width={width}, length={length}"
            )
            stop_sampling = True
            break

        start_time = time.time()
        good_position = False
        candidate_rect_local = None
        while not good_position:
            x_start = int(np.random.choice(obs_x_range))
            y_start = int(np.random.choice(obs_y_range))
            candidate_rect_local = (
                x_start * cfg.horizontal_scale,
                y_start * cfg.horizontal_scale,
                (x_start + width) * cfg.horizontal_scale,
                (y_start + length) * cfg.horizontal_scale,
            )
            good_position = True

            if platform_rect_local is not None:
                good_position = (
                    _rect_to_rect_distance_xy(candidate_rect_local, platform_rect_local) > 0.0
                )

            if good_position:
                for avoid_point_local in avoid_points_local:
                    if (
                        _point_to_rect_distance_xy(avoid_point_local, candidate_rect_local)
                        < obs_dist
                    ):
                        good_position = False
                        break

            if good_position:
                for placed_rect_local in placed_rects_local:
                    if (
                        _rect_to_rect_distance_xy(candidate_rect_local, placed_rect_local)
                        < obs_dist
                    ):
                        good_position = False
                        break

            if (time.time() - start_time) > timeout_s:
                stop_sampling = True
                print(
                    f"[terrain.py WARN] sampling timeout while placing obstacle "
                    f"{placed_count + 1}/{cfg.num_obstacles} after {timeout_s:.2f}s "
                    f"(placed_so_far={placed_count})"
                )
                break

        if stop_sampling:
            break

        placed_rects_local.append(candidate_rect_local)
        placed_count += 1
        # A span of N height samples covers N - 1 grid intervals.
        physical_rect_local = (
            x_start * cfg.horizontal_scale,
            y_start * cfg.horizontal_scale,
            (x_start + width - 1) * cfg.horizontal_scale,
            (y_start + length - 1) * cfg.horizontal_scale,
        )
        _LAST_STATIC_OBS_BOUNDS.append(
            _local_rect_to_world_xyxy(physical_rect_local, offset_x, offset_y)
        )
        hf_raw[x_start : x_start + width, y_start : y_start + length] = height

    if stop_sampling and placed_count < cfg.num_obstacles:
        print(
            f"[terrain.py WARN] sampling stopped early after placing "
            f"{placed_count}/{cfg.num_obstacles} obstacles "
            f"(timeout_per_obstacle={timeout_s:.2f}s)"
        )

    print(
        f"[terrain.py] Generated {len(_LAST_STATIC_OBS_BOUNDS)} "
        "static obstacle bounds (world coords)."
    )
    if len(_LAST_STATIC_OBS_BOUNDS) > 0:
        all_bounds = np.array(_LAST_STATIC_OBS_BOUNDS)
        print(
            f"[terrain.py] bounds range: x=[{all_bounds[:, 0].min():.1f}, "
            f"{all_bounds[:, 2].max():.1f}], "
            f"y=[{all_bounds[:, 1].min():.1f}, {all_bounds[:, 3].max():.1f}]"
        )
        min_rect_gap = _compute_min_rect_gap(placed_rects_local)
        if min_rect_gap is not None:
            print(f"[terrain.py] min_rect_gap_local={min_rect_gap:.3f}m (target>={obs_dist:.3f}m)")

    hf_raw[x1:x2, y1:y2] = 0

    if border_pixels > 0:
        hf_raw[:border_pixels, :] = 0
        hf_raw[-border_pixels:, :] = 0
        hf_raw[:, :border_pixels] = 0
        hf_raw[:, -border_pixels:] = 0

    return np.rint(hf_raw).astype(np.int16)
