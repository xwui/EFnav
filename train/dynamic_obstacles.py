from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from train.footprint_geometry import (
    obb_aabb_signed_clearance,
    obb_circle_signed_clearance,
)

from train.usd_materials import (
    bind_material_to_prim,
    define_unlit_constant_color_material,
)


SHAPE_CYLINDER = 0
SHAPE_CUBOID = 1
SHAPE_PERSON = 2
SHAPE_REGULAR_BOX = 3
SHAPE_CART = 4
SHAPE_THIN_PLATE_X = 5
SHAPE_THIN_PLATE_Y = 6
SHAPE_THIN_ROD = 7
SHAPE_SMALL_PILLAR = 8

SHAPE_NAME_TO_TYPE = {
    "cylinder": SHAPE_CYLINDER,
    "cuboid": SHAPE_CUBOID,
    "person": SHAPE_PERSON,
    "regular_box": SHAPE_REGULAR_BOX,
    "cart": SHAPE_CART,
    "thin_plate_x": SHAPE_THIN_PLATE_X,
    "thin_plate_y": SHAPE_THIN_PLATE_Y,
    "thin_rod": SHAPE_THIN_ROD,
    "small_pillar": SHAPE_SMALL_PILLAR,
}

CYLINDER_SHAPE_TYPES = frozenset(
    {
        SHAPE_CYLINDER,
        SHAPE_PERSON,
        SHAPE_THIN_ROD,
        SHAPE_SMALL_PILLAR,
    }
)

DEFAULT_SHAPE_PROBS = {
    "person": 0.40,
    "regular_box": 0.25,
    "cart": 0.12,
    "thin_plate_x": 0.07,
    "thin_plate_y": 0.07,
    "thin_rod": 0.06,
    "small_pillar": 0.03,
}


_PLACEMENT_ATTEMPTS_PER_GAP = 256
_PLACEMENT_MAX_GAP_RELAXATIONS = 16


def _as_range(value: Optional[List[float]], default: List[float]) -> Tuple[float, float]:
    range_value = default if value is None else value
    if len(range_value) != 2:
        raise ValueError(f"Expected a [min, max] range, got {range_value}")
    low, high = float(range_value[0]), float(range_value[1])
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError(f"Range values must be finite, got {range_value}")
    if low > high:
        raise ValueError(f"Range minimum exceeds maximum: {range_value}")
    return low, high


def _is_cylinder_shape(shape_type: int) -> bool:
    return int(shape_type) in CYLINDER_SHAPE_TYPES


def _cylinder_shape_mask(shape_type: torch.Tensor) -> torch.Tensor:
    return (
        (shape_type == SHAPE_CYLINDER)
        | (shape_type == SHAPE_PERSON)
        | (shape_type == SHAPE_THIN_ROD)
        | (shape_type == SHAPE_SMALL_PILLAR)
    )


class DynamicObstacleManager:
    def __init__(
        self,
        num_obstacles: int,
        spawn_range: List[float],
        vel_range: Tuple[float, float],
        local_range: List[float],
        sim_dt: float,
        height_ranges: Dict[str, List[float]],
        device: str = "cuda:0",
        enable_visualization: bool = True,
        max_obs_width: float = 1.0,
        max_obs_height: float = 2.0,
        shape_probs: Optional[dict] = None,
        cylinder_size_range: Optional[List[float]] = None,
        cuboid_size_x_range: Optional[List[float]] = None,
        cuboid_size_y_range: Optional[List[float]] = None,
        person_size_range: Optional[List[float]] = None,
        regular_box_size_x_range: Optional[List[float]] = None,
        regular_box_size_y_range: Optional[List[float]] = None,
        cart_size_x_range: Optional[List[float]] = None,
        cart_size_y_range: Optional[List[float]] = None,
        thin_plate_long_range: Optional[List[float]] = None,
        thin_plate_short_range: Optional[List[float]] = None,
        thin_rod_size_range: Optional[List[float]] = None,
        small_pillar_size_range: Optional[List[float]] = None,
        visual_colors: Optional[List[Tuple[float, float, float]]] = None,
        unlit_display_colors: bool = False,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(
                "Unknown DynamicObstacleManager option(s): " + ", ".join(sorted(kwargs))
            )
        if int(num_obstacles) < 0:
            raise ValueError("num_obstacles must be non-negative")
        if len(spawn_range) < 2 or len(local_range) < 2:
            raise ValueError("spawn_range and local_range must each contain XY extents")
        self.spawn_range = [float(value) for value in spawn_range[:2]]
        self.local_range = [float(value) for value in local_range[:2]]
        if not all(np.isfinite(self.spawn_range + self.local_range)):
            raise ValueError("spawn_range and local_range must contain finite values")
        if any(value <= 0.0 for value in self.spawn_range + self.local_range):
            raise ValueError("spawn_range and local_range extents must be positive")
        self.vel_range = _as_range(list(vel_range), [0.5, 1.5])
        self.dt = float(sim_dt)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError(f"sim_dt must be positive and finite, got {sim_dt}")
        self.device = device
        self.enable_visualization = enable_visualization
        self.max_obs_width = max_obs_width
        self.max_obs_height = float(max_obs_height)
        if not np.isfinite(self.max_obs_height) or self.max_obs_height <= 0.0:
            raise ValueError(f"max_obs_height must be positive and finite, got {max_obs_height!r}")
        self.num_obstacles = int(num_obstacles)
        self.unlit_display_colors = bool(unlit_display_colors)

        self.shape_probs = self._normalize_shape_probs(shape_probs)
        self.height_ranges = self._validate_height_ranges(height_ranges)
        self._height_ranges_by_type = {
            SHAPE_NAME_TO_TYPE[name]: value_range
            for name, value_range in self.height_ranges.items()
        }
        self._shape_type_choices = np.array(
            [SHAPE_NAME_TO_TYPE[name] for name in self.shape_probs.keys()],
            dtype=np.int64,
        )
        self._shape_prob_values = np.array(list(self.shape_probs.values()), dtype=np.float64)

        self.cylinder_size_range = _as_range(
            cylinder_size_range, [max_obs_width / 4.0, max_obs_width]
        )
        self.cuboid_size_x_range = _as_range(
            cuboid_size_x_range, [max_obs_width / 2.0, max_obs_width]
        )
        self.cuboid_size_y_range = _as_range(
            cuboid_size_y_range, [max_obs_width / 4.0, max_obs_width * 0.8]
        )
        self.person_size_range = _as_range(person_size_range, [0.35, 0.55])
        self.regular_box_size_x_range = _as_range(regular_box_size_x_range, [0.35, 0.75])
        self.regular_box_size_y_range = _as_range(regular_box_size_y_range, [0.25, 0.55])
        self.cart_size_x_range = _as_range(cart_size_x_range, [0.65, 1.00])
        self.cart_size_y_range = _as_range(cart_size_y_range, [0.35, 0.60])
        self.thin_plate_long_range = _as_range(thin_plate_long_range, [0.80, 1.20])
        self.thin_plate_short_range = _as_range(thin_plate_short_range, [0.06, 0.15])
        self.thin_rod_size_range = _as_range(thin_rod_size_range, [0.08, 0.16])
        self.small_pillar_size_range = _as_range(small_pillar_size_range, [0.15, 0.30])
        if visual_colors is None:
            self.visual_colors = [(0.25, 0.35, 0.45)] * self.num_obstacles
        else:
            if len(visual_colors) != self.num_obstacles:
                raise ValueError(
                    "Dynamic obstacle visual color count must match num_obstacles: "
                    f"colors={len(visual_colors)}, obstacles={self.num_obstacles}"
                )
            self.visual_colors = []
            for index, color in enumerate(visual_colors):
                if len(color) != 3:
                    raise ValueError(f"visual_colors[{index}] must contain three RGB values")
                parsed = tuple(float(channel) for channel in color)
                if not all(np.isfinite(parsed)) or not all(
                    0.0 <= channel <= 1.0 for channel in parsed
                ):
                    raise ValueError(
                        f"visual_colors[{index}] must be finite and within [0, 1], got {parsed}"
                    )
                self.visual_colors.append(parsed)

        self.dyn_obs_pos = None
        self.dyn_obs_goal = None
        self.dyn_obs_origin = None
        self.dyn_obs_vel = None
        self.dyn_obs_size = None
        self.dyn_obs_height = None
        self.dyn_obs_shape_type = None
        self.dyn_obs_vel_norm = None
        self.dyn_obs_state = None

        self.dyn_obs_step_count = 0

        self._visual_prim_paths: List[str] = []
        self._visual_created = False
        self._visual_ops = []

    @staticmethod
    def _normalize_shape_probs(shape_probs: Optional[dict]) -> Dict[str, float]:
        raw_shape_probs = shape_probs if shape_probs is not None else DEFAULT_SHAPE_PROBS
        if not isinstance(raw_shape_probs, dict) or not raw_shape_probs:
            raise ValueError("shape_probs must be a non-empty mapping")
        unknown = sorted(set(raw_shape_probs) - set(SHAPE_NAME_TO_TYPE))
        if unknown:
            raise ValueError(f"Unknown dynamic obstacle shape(s): {unknown}")
        valid_probs = {}
        for name, prob in raw_shape_probs.items():
            value = float(prob)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"shape_probs[{name!r}] must be finite and non-negative, got {prob!r}"
                )
            valid_probs[name] = value
        prob_sum = sum(valid_probs.values())
        if prob_sum <= 0.0:
            raise ValueError("shape_probs must contain at least one positive weight")
        return {name: prob / prob_sum for name, prob in valid_probs.items()}

    def _validate_height_ranges(
        self,
        height_ranges: Dict[str, List[float]],
    ) -> Dict[str, Tuple[float, float]]:
        if not isinstance(height_ranges, dict) or not height_ranges:
            raise ValueError("height_ranges must be a non-empty mapping")
        unknown = sorted(set(height_ranges) - set(SHAPE_NAME_TO_TYPE))
        if unknown:
            raise ValueError(f"Unknown dynamic obstacle height range shape(s): {unknown}")

        enabled_shapes = {
            name for name, probability in self.shape_probs.items() if probability > 0.0
        }
        missing = sorted(enabled_shapes - set(height_ranges))
        if missing:
            raise ValueError(
                f"height_ranges is missing enabled dynamic obstacle shape(s): {missing}"
            )

        validated = {}
        for name, value_range in height_ranges.items():
            low, high = _as_range(value_range, [0.0, 0.0])
            if low <= 0.0:
                raise ValueError(f"height_ranges[{name!r}] minimum must be positive, got {low}")
            if high > self.max_obs_height:
                raise ValueError(
                    f"height_ranges[{name!r}] maximum {high} exceeds "
                    f"max_obs_height={self.max_obs_height}"
                )
            validated[name] = (low, high)
        return validated

    def _sample_shape_type(self) -> int:
        return int(np.random.choice(self._shape_type_choices, p=self._shape_prob_values))

    @staticmethod
    def _sample_range(value_range: Tuple[float, float]) -> float:
        return float(np.random.uniform(*value_range))

    def _sample_footprint_size(self, shape_type: int) -> Tuple[float, float]:
        if shape_type == SHAPE_PERSON:
            diameter = self._sample_range(self.person_size_range)
            return diameter, diameter
        if shape_type == SHAPE_THIN_ROD:
            diameter = self._sample_range(self.thin_rod_size_range)
            return diameter, diameter
        if shape_type == SHAPE_SMALL_PILLAR:
            diameter = self._sample_range(self.small_pillar_size_range)
            return diameter, diameter
        if shape_type == SHAPE_CYLINDER:
            diameter = self._sample_range(self.cylinder_size_range)
            return diameter, diameter

        if shape_type == SHAPE_REGULAR_BOX:
            size_x = self._sample_range(self.regular_box_size_x_range)
            size_y = self._sample_range(self.regular_box_size_y_range)
            return size_x, size_y
        if shape_type == SHAPE_CART:
            size_x = self._sample_range(self.cart_size_x_range)
            size_y = self._sample_range(self.cart_size_y_range)
            return size_x, size_y
        if shape_type == SHAPE_THIN_PLATE_X:
            size_x = self._sample_range(self.thin_plate_long_range)
            size_y = self._sample_range(self.thin_plate_short_range)
            return size_x, size_y
        if shape_type == SHAPE_THIN_PLATE_Y:
            size_x = self._sample_range(self.thin_plate_short_range)
            size_y = self._sample_range(self.thin_plate_long_range)
            return size_x, size_y

        size_x = self._sample_range(self.cuboid_size_x_range)
        size_y = self._sample_range(self.cuboid_size_y_range)
        return size_x, size_y

    def _sample_visual_height(self, shape_type: int) -> float:
        try:
            value_range = self._height_ranges_by_type[int(shape_type)]
        except KeyError as exc:
            raise ValueError(
                f"No configured height range for dynamic obstacle shape type {shape_type}"
            ) from exc
        return self._sample_range(value_range)

    @staticmethod
    def _footprint_bounding_radius(shape_type: int, size_x: float, size_y: float) -> float:
        if _is_cylinder_shape(shape_type):
            return size_x / 2.0
        return 0.5 * float(np.hypot(size_x, size_y))

    def create_obstacles(self):
        """Generate obstacle positions, sizes, and velocities in tensors."""
        if self.num_obstacles == 0:
            print("[DynamicObstacleManager] num_obstacles=0, skipping creation")
            return

        self.dyn_obs_pos = torch.zeros(
            self.num_obstacles, 2, dtype=torch.float32, device=self.device
        )
        self.dyn_obs_goal = torch.zeros(
            self.num_obstacles, 2, dtype=torch.float32, device=self.device
        )
        self.dyn_obs_origin = torch.zeros(
            self.num_obstacles, 2, dtype=torch.float32, device=self.device
        )
        self.dyn_obs_vel = torch.zeros(
            self.num_obstacles, 2, dtype=torch.float32, device=self.device
        )
        self.dyn_obs_size = torch.zeros(
            self.num_obstacles, 2, dtype=torch.float32, device=self.device
        )
        self.dyn_obs_height = torch.zeros(
            self.num_obstacles, 1, dtype=torch.float32, device=self.device
        )
        self.dyn_obs_shape_type = torch.zeros(
            self.num_obstacles, dtype=torch.long, device=self.device
        )
        self.dyn_obs_vel_norm = torch.zeros(
            self.num_obstacles, 1, dtype=torch.float32, device=self.device
        )
        self.dyn_obs_state = torch.zeros(
            self.num_obstacles, 13, dtype=torch.float32, device=self.device
        )
        self.dyn_obs_state[:, 3] = 1.0

        def check_pos_validity(prev_obs_list, curr_pos, curr_radius, margin):
            for prev_pos, prev_radius in prev_obs_list:
                if np.linalg.norm(curr_pos - prev_pos) <= (curr_radius + prev_radius + margin):
                    return False
            return True

        base_gap = 2 * np.sqrt(
            self.spawn_range[0] * self.spawn_range[1] / max(1, self.num_obstacles)
        )
        current_gap = base_gap
        prev_obs_list = []

        for idx in range(self.num_obstacles):
            shape_type = self._sample_shape_type()
            size_x, size_y = self._sample_footprint_size(shape_type)
            height = self._sample_visual_height(shape_type)
            bounding_radius = self._footprint_bounding_radius(shape_type, size_x, size_y)

            for _ in range(_PLACEMENT_MAX_GAP_RELAXATIONS):
                for _ in range(_PLACEMENT_ATTEMPTS_PER_GAP):
                    ox = np.random.uniform(-self.spawn_range[0], self.spawn_range[0])
                    oy = np.random.uniform(-self.spawn_range[1], self.spawn_range[1])
                    curr_pos = np.array([ox, oy], dtype=np.float32)
                    valid = check_pos_validity(
                        prev_obs_list,
                        curr_pos,
                        bounding_radius,
                        current_gap,
                    )
                    if valid:
                        prev_obs_list.append((curr_pos, bounding_radius))
                        break
                else:
                    current_gap *= 0.8
                    continue
                break
            else:
                raise RuntimeError(
                    "Unable to place dynamic obstacle after "
                    f"{_PLACEMENT_MAX_GAP_RELAXATIONS} gap relaxations and "
                    f"{_PLACEMENT_ATTEMPTS_PER_GAP} candidates each. "
                    "Reduce obstacle density or enlarge env_dyn.spawn_range."
                )

            current_gap = base_gap

            self.dyn_obs_origin[idx] = torch.tensor(
                [ox, oy], dtype=torch.float32, device=self.device
            )
            self.dyn_obs_pos[idx] = torch.tensor([ox, oy], dtype=torch.float32, device=self.device)
            self.dyn_obs_size[idx] = torch.tensor(
                [size_x, size_y], dtype=torch.float32, device=self.device
            )
            self.dyn_obs_height[idx, 0] = height
            self.dyn_obs_shape_type[idx] = shape_type
            oz = height / 2.0
            self.dyn_obs_state[idx, 0] = ox
            self.dyn_obs_state[idx, 1] = oy
            self.dyn_obs_state[idx, 2] = oz

        if self.enable_visualization:
            self._create_visual_prims()

        print(
            f"[DynamicObstacleManager] Created {self.num_obstacles} obstacles "
            f"(vis={'ON' if self._visual_created else 'OFF'}, "
            f"unique_colors={len(set(self.visual_colors))}). "
            f"Range: X=[{self.dyn_obs_origin[:, 0].min():.1f}, "
            f"{self.dyn_obs_origin[:, 0].max():.1f}], "
            f"Y=[{self.dyn_obs_origin[:, 1].min():.1f}, {self.dyn_obs_origin[:, 1].max():.1f}]"
        )

    def _create_visual_prims(self):
        """Create visual-only USD prims."""
        try:
            from pxr import Gf, UsdGeom, Vt
            import omni.usd
        except ImportError as e:
            raise RuntimeError(
                "Dynamic obstacle visualization requires the USD API, but it is not available."
            ) from e

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("Dynamic obstacle visualization requires a valid USD stage.")

        parent_path = "/World/DynObsVisual"
        UsdGeom.Xform.Define(stage, parent_path)

        self._visual_ops = []
        self._visual_prim_paths = []

        for idx in range(self.num_obstacles):
            ox = float(self.dyn_obs_state[idx, 0].item())
            oy = float(self.dyn_obs_state[idx, 1].item())
            oz = float(self.dyn_obs_state[idx, 2].item())
            shape_type = int(self.dyn_obs_shape_type[idx].item())
            size_x = float(self.dyn_obs_size[idx, 0].item())
            size_y = float(self.dyn_obs_size[idx, 1].item())
            height = float(self.dyn_obs_height[idx, 0].item())
            color = self.visual_colors[idx]
            display_color = Vt.Vec3fArray([Gf.Vec3f(*color)])

            prim_path = f"{parent_path}/obs_{idx:03d}"
            xform = UsdGeom.Xform.Define(stage, prim_path)
            translate_op = xform.AddTranslateOp()
            translate_op.Set(Gf.Vec3d(ox, oy, oz))
            if not _is_cylinder_shape(shape_type):
                scale_op = xform.AddScaleOp()
                scale_op.Set(Gf.Vec3f(size_x, size_y, height))
            self._visual_ops.append(translate_op)

            geom_path = f"{prim_path}/geom"
            if _is_cylinder_shape(shape_type):
                cylinder = UsdGeom.Cylinder.Define(stage, geom_path)
                cylinder.GetRadiusAttr().Set(size_x / 2.0)
                cylinder.GetHeightAttr().Set(height)
                cylinder.GetAxisAttr().Set("Z")
                cylinder.GetDisplayColorAttr().Set(display_color)
                geom_prim = cylinder.GetPrim()
            else:
                cube = UsdGeom.Cube.Define(stage, geom_path)
                cube.GetSizeAttr().Set(1.0)
                cube.GetDisplayColorAttr().Set(display_color)
                geom_prim = cube.GetPrim()

            if self.unlit_display_colors:
                unlit_material = define_unlit_constant_color_material(
                    stage,
                    material_path=f"/World/Looks/NavGO2DynamicColors/obs_{idx:03d}",
                    color=color,
                )
                bind_material_to_prim(geom_prim, unlit_material)

            self._visual_prim_paths.append(prim_path)

        if len(self._visual_ops) != self.num_obstacles:
            raise RuntimeError(
                f"Created {len(self._visual_ops)} dynamic obstacle visual prims, "
                f"expected {self.num_obstacles}."
            )

        self._visual_created = True
        print(
            f"[DynamicObstacleManager] Created {len(self._visual_prim_paths)} "
            f"visual-only USD prims (unlit_display_colors={self.unlit_display_colors})"
        )

    def _update_visual_poses(self):
        """Update visual prim positions via cached USD Xform translate ops."""
        if not self._visual_created:
            return

        if len(self._visual_ops) != self.num_obstacles:
            raise RuntimeError(
                f"Dynamic obstacle visual op count mismatch: "
                f"expected {self.num_obstacles}, got {len(self._visual_ops)}."
            )

        from pxr import Gf

        positions = (
            torch.cat(
                (self.dyn_obs_pos, self.dyn_obs_state[:, 2:3]),
                dim=-1,
            )
            .detach()
            .cpu()
            .tolist()
        )
        for op, (x, y, z) in zip(self._visual_ops, positions):
            op.Set(Gf.Vec3d(float(x), float(y), float(z)))

    def move_obstacles(self):
        """Move obstacles towards their goals each step."""
        if self.num_obstacles == 0 or self.dyn_obs_pos is None:
            return

        if self.dyn_obs_step_count != 0:
            dyn_obs_goal_dist = torch.norm(self.dyn_obs_pos - self.dyn_obs_goal, dim=1)
        else:
            dyn_obs_goal_dist = torch.zeros(self.num_obstacles, device=self.device)

        dyn_obs_new_goal_mask = dyn_obs_goal_dist < 0.5
        sample_x_local = -self.local_range[0] + 2.0 * self.local_range[0] * torch.rand(
            self.num_obstacles, dtype=torch.float32, device=self.device
        )
        sample_y_local = -self.local_range[1] + 2.0 * self.local_range[1] * torch.rand(
            self.num_obstacles, dtype=torch.float32, device=self.device
        )
        sample_goal_local = torch.stack([sample_x_local, sample_y_local], dim=1)
        candidate_goals = self.dyn_obs_origin + sample_goal_local
        self.dyn_obs_goal.copy_(
            torch.where(
                dyn_obs_new_goal_mask.unsqueeze(-1),
                candidate_goals,
                self.dyn_obs_goal,
            )
        )

        self.dyn_obs_goal[:, 0] = torch.clamp(
            self.dyn_obs_goal[:, 0], min=-self.spawn_range[0], max=self.spawn_range[0]
        )
        self.dyn_obs_goal[:, 1] = torch.clamp(
            self.dyn_obs_goal[:, 1], min=-self.spawn_range[1], max=self.spawn_range[1]
        )

        refresh_speed = self.dyn_obs_step_count % max(1, int(2.0 / self.dt)) == 0
        if refresh_speed:
            self.dyn_obs_vel_norm = self.vel_range[0] + (
                self.vel_range[1] - self.vel_range[0]
            ) * torch.rand(self.num_obstacles, 1, dtype=torch.float32, device=self.device)
        goal_dir = self.dyn_obs_goal - self.dyn_obs_pos
        goal_dist = torch.norm(goal_dir, dim=1, keepdim=True).clamp(min=1e-6)
        goal_velocity = self.dyn_obs_vel_norm * (goal_dir / goal_dist)
        if refresh_speed:
            self.dyn_obs_vel.copy_(goal_velocity)
        else:
            self.dyn_obs_vel.copy_(
                torch.where(
                    dyn_obs_new_goal_mask.unsqueeze(-1),
                    goal_velocity,
                    self.dyn_obs_vel,
                )
            )

        self.dyn_obs_pos += self.dyn_obs_vel * self.dt

        self.dyn_obs_pos[:, 0] = torch.clamp(
            self.dyn_obs_pos[:, 0], min=-self.spawn_range[0], max=self.spawn_range[0]
        )
        self.dyn_obs_pos[:, 1] = torch.clamp(
            self.dyn_obs_pos[:, 1], min=-self.spawn_range[1], max=self.spawn_range[1]
        )

        self.dyn_obs_state[:, 0] = self.dyn_obs_pos[:, 0]
        self.dyn_obs_state[:, 1] = self.dyn_obs_pos[:, 1]

        self._update_visual_poses()
        self.dyn_obs_step_count += 1

    def reset(self):
        """Reset all obstacles to their origin positions."""
        if self.dyn_obs_pos is not None:
            self.dyn_obs_pos[:] = self.dyn_obs_origin.clone()
            self.dyn_obs_state[:, 0] = self.dyn_obs_pos[:, 0]
            self.dyn_obs_state[:, 1] = self.dyn_obs_pos[:, 1]
            self.dyn_obs_goal.zero_()
            self.dyn_obs_vel.zero_()
            self.dyn_obs_step_count = 0
            self._update_visual_poses()


def _compute_dynamic_clearance_all(
    robot_centers: torch.Tensor,
    robot_yaw: torch.Tensor,
    robot_half_length: float,
    robot_half_width: float,
    dyn_obs_pos: torch.Tensor,
    dyn_obs_size: torch.Tensor,
    dyn_obs_shape_type: torch.Tensor,
) -> torch.Tensor:
    """Return exact signed footprint clearance to every dynamic obstacle."""
    size_x = dyn_obs_size[:, 0]
    size_y = dyn_obs_size[:, 1]
    cylinder_clearance = obb_circle_signed_clearance(
        robot_centers=robot_centers,
        robot_yaw=robot_yaw,
        robot_half_length=robot_half_length,
        robot_half_width=robot_half_width,
        circle_centers=dyn_obs_pos,
        circle_radii=size_x / 2.0,
    )
    cuboid_bounds = torch.stack(
        (
            dyn_obs_pos[:, 0] - size_x / 2.0,
            dyn_obs_pos[:, 1] - size_y / 2.0,
            dyn_obs_pos[:, 0] + size_x / 2.0,
            dyn_obs_pos[:, 1] + size_y / 2.0,
        ),
        dim=-1,
    )
    cuboid_clearance, _ = obb_aabb_signed_clearance(
        robot_centers=robot_centers,
        robot_yaw=robot_yaw,
        robot_half_length=robot_half_length,
        robot_half_width=robot_half_width,
        obstacle_bounds=cuboid_bounds,
    )
    return torch.where(
        _cylinder_shape_mask(dyn_obs_shape_type).unsqueeze(0),
        cylinder_clearance,
        cuboid_clearance,
    )


def compute_dynamic_obstacle_metrics(
    robot_pos: torch.Tensor,
    dyn_obs_pos: torch.Tensor,
    dyn_obs_size: torch.Tensor,
    dyn_obs_shape_type: torch.Tensor,
    obstacle_distance_cap: float = 10.0,
    device: str = "cuda:0",
    robot_yaw: Optional[torch.Tensor] = None,
    robot_half_length: float = 0.35,
    robot_half_width: float = 0.175,
):
    """Compute dynamic-obstacle collision metrics for rewards only."""
    num_envs = robot_pos.shape[0]
    num_obstacles = dyn_obs_pos.shape[0] if dyn_obs_pos is not None else 0
    dyn_collision = torch.zeros(num_envs, dtype=torch.bool, device=device)
    dyn_obs_clearance_all = torch.full(
        (num_envs, max(1, num_obstacles)), obstacle_distance_cap, device=device
    )

    if num_obstacles == 0 or dyn_obs_pos is None:
        return dyn_collision, dyn_obs_clearance_all

    if robot_yaw is None:
        raise ValueError("robot_yaw is required for oriented-footprint metrics")

    clearance_all = _compute_dynamic_clearance_all(
        robot_centers=robot_pos[:, :2],
        robot_yaw=robot_yaw,
        robot_half_length=robot_half_length,
        robot_half_width=robot_half_width,
        dyn_obs_pos=dyn_obs_pos,
        dyn_obs_size=dyn_obs_size,
        dyn_obs_shape_type=dyn_obs_shape_type,
    )
    dyn_obs_clearance_all = clearance_all.clamp(max=obstacle_distance_cap)
    dyn_collision = clearance_all.min(dim=-1).values < 0.0

    return dyn_collision, dyn_obs_clearance_all


def _integrate_constant_body_twist_2d(
    position_world: torch.Tensor,
    velocity_world: torch.Tensor,
    yaw: torch.Tensor,
    yaw_rate: torch.Tensor,
    prediction_time: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate a constant body-frame planar twist over a short horizon."""
    time_s = torch.as_tensor(
        prediction_time,
        dtype=position_world.dtype,
        device=position_world.device,
    )
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)

    velocity_body_x = cos_yaw * velocity_world[:, 0] + sin_yaw * velocity_world[:, 1]
    velocity_body_y = -sin_yaw * velocity_world[:, 0] + cos_yaw * velocity_world[:, 1]

    angle = yaw_rate * time_s
    # torch.sinc uses pi-scaled arguments.
    sinc_angle = torch.sinc(angle / torch.pi)
    sinc_half_angle = torch.sinc(angle / (2.0 * torch.pi))
    coefficient_a = time_s * sinc_angle
    coefficient_b = time_s * 0.5 * angle * sinc_half_angle.square()

    delta_body_x = coefficient_a * velocity_body_x - coefficient_b * velocity_body_y
    delta_body_y = coefficient_b * velocity_body_x + coefficient_a * velocity_body_y
    delta_world = torch.stack(
        (
            cos_yaw * delta_body_x - sin_yaw * delta_body_y,
            sin_yaw * delta_body_x + cos_yaw * delta_body_y,
        ),
        dim=-1,
    )
    return position_world + delta_world, yaw + angle


def compute_dynamic_obstacle_predictive_risk(
    robot_pos: torch.Tensor,
    robot_vel: torch.Tensor,
    robot_yaw: torch.Tensor,
    robot_yaw_rate: torch.Tensor,
    dyn_obs_pos: torch.Tensor,
    dyn_obs_vel: torch.Tensor,
    dyn_obs_size: torch.Tensor,
    dyn_obs_shape_type: torch.Tensor,
    prediction_times: Tuple[float, ...],
    safe_clearance: float,
    obstacle_distance_cap: float = 10.0,
    robot_half_length: float = 0.35,
    robot_half_width: float = 0.175,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict risk using current world velocity as a constant body twist."""
    num_envs = robot_pos.shape[0]
    if dyn_obs_pos is None or dyn_obs_pos.shape[0] == 0:
        return (
            robot_pos.new_zeros(num_envs),
            robot_pos.new_full((num_envs,), obstacle_distance_cap),
        )

    min_future_clearance = robot_pos.new_full((num_envs,), obstacle_distance_cap)
    for prediction_time in prediction_times:
        future_robot_pos, future_robot_yaw = _integrate_constant_body_twist_2d(
            position_world=robot_pos[:, :2],
            velocity_world=robot_vel,
            yaw=robot_yaw,
            yaw_rate=robot_yaw_rate,
            prediction_time=prediction_time,
        )
        future_clearance_all = _compute_dynamic_clearance_all(
            robot_centers=future_robot_pos,
            robot_yaw=future_robot_yaw,
            robot_half_length=robot_half_length,
            robot_half_width=robot_half_width,
            dyn_obs_pos=dyn_obs_pos + dyn_obs_vel * prediction_time,
            dyn_obs_size=dyn_obs_size,
            dyn_obs_shape_type=dyn_obs_shape_type,
        )
        min_future_clearance = torch.minimum(
            min_future_clearance,
            future_clearance_all.min(dim=-1).values,
        )

    risk_ratio = ((safe_clearance - min_future_clearance) / safe_clearance).clamp(min=0.0, max=1.0)
    return risk_ratio.square(), min_future_clearance
