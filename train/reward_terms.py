import torch


def obstacle_danger_goal_shaping_scale(
    static_warning_risk: torch.Tensor,
    dynamic_prediction_risk: torch.Tensor,
    *,
    static_warning_max: float,
    minimum_scale: float = 0.30,
) -> torch.Tensor:
    """Attenuate goal-direction shaping while obstacle danger is active."""
    if static_warning_risk.shape != dynamic_prediction_risk.shape:
        raise ValueError("static and dynamic risk tensors must have matching shapes.")
    if static_warning_max <= 0.0:
        raise ValueError("static_warning_max must be positive.")
    if not 0.0 <= minimum_scale <= 1.0:
        raise ValueError("minimum_scale must be in [0, 1].")

    static_danger = (static_warning_risk / static_warning_max).clamp(min=0.0, max=1.0)
    dynamic_danger = dynamic_prediction_risk.clamp(min=0.0, max=1.0)
    obstacle_danger = torch.maximum(static_danger, dynamic_danger)
    return 1.0 - (1.0 - minimum_scale) * obstacle_danger


def unweighted_dynamic_prediction_danger(
    near_prediction_risk: torch.Tensor,
    far_prediction_risk: torch.Tensor,
) -> torch.Tensor:
    """d_dyn = sqrt(clamp(max(r_near, r_far), 0, 1)) using unweighted far risk."""
    if near_prediction_risk.shape != far_prediction_risk.shape:
        raise ValueError("near and far prediction-risk tensors must have matching shapes.")
    combined_risk = torch.maximum(
        near_prediction_risk,
        far_prediction_risk,
    ).clamp(min=0.0, max=1.0)
    return combined_risk.sqrt()


def heading_alignment_value(heading_error: torch.Tensor) -> torch.Tensor:
    """Compute the heading reward from angular error in radians."""
    return torch.exp(-heading_error.square()) - 1.0


def task_aligned_outer_corridor_penalty(
    robot_pos_xy: torch.Tensor,
    target_pos_xy: torch.Tensor,
    *,
    soft_start: float,
    soft_full: float,
) -> torch.Tensor:
    """Penalize transverse travel outside the obstacle-field corridor."""
    if robot_pos_xy.shape != target_pos_xy.shape or robot_pos_xy.shape[-1] != 2:
        raise ValueError("robot_pos_xy and target_pos_xy must have matching [..., 2] shapes.")
    if soft_start < 0.0 or soft_full <= soft_start:
        raise ValueError("soft corridor limits must satisfy 0 <= start < full.")

    target_on_x_edge = target_pos_xy[..., 0].abs() > target_pos_xy[..., 1].abs()
    cross_track_distance = torch.where(
        target_on_x_edge,
        robot_pos_xy[..., 1].abs(),
        robot_pos_xy[..., 0].abs(),
    )
    corridor_risk = ((cross_track_distance - soft_start) / (soft_full - soft_start)).clamp(
        min=0.0, max=1.0
    )
    return -corridor_risk.square()
