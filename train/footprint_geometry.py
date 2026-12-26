"""Vectorized planar clearance queries for an oriented robot footprint."""

import torch


def _obb_axes(yaw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    forward = torch.stack((cos_yaw, sin_yaw), dim=-1)
    left = torch.stack((-sin_yaw, cos_yaw), dim=-1)
    return forward, left


def obb_aabb_signed_clearance(
    robot_centers: torch.Tensor,
    robot_yaw: torch.Tensor,
    robot_half_length: float,
    robot_half_width: float,
    obstacle_bounds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return signed clearance (negative for overlap) and direction toward each obstacle."""
    num_envs = robot_centers.shape[0]
    num_obstacles = obstacle_bounds.shape[0]
    if num_obstacles == 0:
        return (
            robot_centers.new_empty((num_envs, 0)),
            robot_centers.new_empty((num_envs, 0, 2)),
        )

    forward, left = _obb_axes(robot_yaw)
    half_length = robot_centers.new_tensor(float(robot_half_length))
    half_width = robot_centers.new_tensor(float(robot_half_width))

    corner_signs = robot_centers.new_tensor(((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)))
    robot_corners = (
        robot_centers[:, None, :]
        + corner_signs[None, :, 0:1] * half_length * forward[:, None, :]
        + corner_signs[None, :, 1:2] * half_width * left[:, None, :]
    )

    bounds_min = obstacle_bounds[:, :2]
    bounds_max = obstacle_bounds[:, 2:]
    closest_on_aabb = torch.maximum(
        torch.minimum(robot_corners[:, None, :, :], bounds_max[None, :, None, :]),
        bounds_min[None, :, None, :],
    )
    robot_corner_vectors = closest_on_aabb - robot_corners[:, None, :, :]
    robot_corner_distances = robot_corner_vectors.norm(dim=-1)

    x_min, y_min, x_max, y_max = obstacle_bounds.unbind(dim=-1)
    aabb_corners = torch.stack(
        (
            torch.stack((x_min, y_min), dim=-1),
            torch.stack((x_min, y_max), dim=-1),
            torch.stack((x_max, y_min), dim=-1),
            torch.stack((x_max, y_max), dim=-1),
        ),
        dim=1,
    )
    corner_relative = aabb_corners[None, :, :, :] - robot_centers[:, None, None, :]
    local_forward = (corner_relative * forward[:, None, None, :]).sum(dim=-1)
    local_left = (corner_relative * left[:, None, None, :]).sum(dim=-1)
    closest_on_obb = (
        robot_centers[:, None, None, :]
        + local_forward.clamp(min=-float(robot_half_length), max=float(robot_half_length))[
            ..., None
        ]
        * forward[:, None, None, :]
        + local_left.clamp(min=-float(robot_half_width), max=float(robot_half_width))[..., None]
        * left[:, None, None, :]
    )
    aabb_corner_vectors = aabb_corners[None, :, :, :] - closest_on_obb
    aabb_corner_distances = aabb_corner_vectors.norm(dim=-1)

    candidate_distances = torch.cat((robot_corner_distances, aabb_corner_distances), dim=2)
    candidate_vectors = torch.cat((robot_corner_vectors, aabb_corner_vectors), dim=2)
    outside_distance, nearest_index = candidate_distances.min(dim=2)
    nearest_vector = candidate_vectors.gather(
        2,
        nearest_index[..., None, None].expand(-1, -1, 1, 2),
    ).squeeze(2)

    aabb_centers = 0.5 * (bounds_min + bounds_max)
    aabb_half_extents = 0.5 * (bounds_max - bounds_min)
    center_delta = aabb_centers[None, :, :] - robot_centers[:, None, :]
    abs_cos = torch.cos(robot_yaw).abs()[:, None]
    abs_sin = torch.sin(robot_yaw).abs()[:, None]
    delta_x = center_delta[..., 0]
    delta_y = center_delta[..., 1]
    extent_x = aabb_half_extents[None, :, 0]
    extent_y = aabb_half_extents[None, :, 1]

    overlap_x = extent_x + half_length * abs_cos + half_width * abs_sin - delta_x.abs()
    overlap_y = extent_y + half_length * abs_sin + half_width * abs_cos - delta_y.abs()
    delta_forward = (center_delta * forward[:, None, :]).sum(dim=-1)
    delta_left = (center_delta * left[:, None, :]).sum(dim=-1)
    overlap_forward = half_length + extent_x * abs_cos + extent_y * abs_sin - delta_forward.abs()
    overlap_left = half_width + extent_x * abs_sin + extent_y * abs_cos - delta_left.abs()
    overlaps = torch.stack((overlap_x, overlap_y, overlap_forward, overlap_left), dim=-1)
    intersects = (overlaps >= 0.0).all(dim=-1)
    penetration = overlaps.min(dim=-1).values.clamp(min=0.0)
    signed_clearance = torch.where(intersects, -penetration, outside_distance)

    center_direction = center_delta / center_delta.norm(dim=-1, keepdim=True).clamp(min=1.0e-6)
    outside_direction = nearest_vector / outside_distance[..., None].clamp(min=1.0e-6)
    direction = torch.where(intersects[..., None], center_direction, outside_direction)
    return signed_clearance, direction


def obb_circle_signed_clearance(
    robot_centers: torch.Tensor,
    robot_yaw: torch.Tensor,
    robot_half_length: float,
    robot_half_width: float,
    circle_centers: torch.Tensor,
    circle_radii: torch.Tensor,
) -> torch.Tensor:
    """Return exact signed clearance between OBBs and circles."""
    if circle_centers.shape[0] == 0:
        return robot_centers.new_empty((robot_centers.shape[0], 0))

    forward, left = _obb_axes(robot_yaw)
    relative = circle_centers[None, :, :] - robot_centers[:, None, :]
    local = torch.stack(
        (
            (relative * forward[:, None, :]).sum(dim=-1),
            (relative * left[:, None, :]).sum(dim=-1),
        ),
        dim=-1,
    )
    half_extents = robot_centers.new_tensor((float(robot_half_length), float(robot_half_width)))
    q = local.abs() - half_extents
    outside_distance = q.clamp(min=0.0).norm(dim=-1)
    inside_distance = q.max(dim=-1).values.clamp(max=0.0)
    return outside_distance + inside_distance - circle_radii[None, :]
