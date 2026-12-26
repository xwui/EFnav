import hashlib
import math
import os
from pathlib import Path

import torch
import numpy as np

from typing import Any

from tensordict.tensordict import TensorDict, TensorDictBase
from torchrl.data import (
    UnboundedContinuousTensorSpec,
    CompositeSpec,
    DiscreteTensorSpec,
    BoundedTensorSpec,
)

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from go2.go2_ctrl import set_vel_command, init_base_vel_cmd, get_rsl_rough_policy

from train.dynamic_obstacles import (
    DEFAULT_SHAPE_PROBS,
    DynamicObstacleManager,
    compute_dynamic_obstacle_metrics,
    compute_dynamic_obstacle_predictive_risk,
)
from train.footprint_geometry import obb_aabb_signed_clearance
from train.appearance import (
    AppearanceColorSampler,
    floor_gain,
    select_floor_style,
    assign_points_to_obstacle_bounds,
)
from train.usd_materials import (
    bind_material_to_prim,
    define_unlit_display_color_material,
)
from train.reward_terms import (
    heading_alignment_value,
    obstacle_danger_goal_shaping_scale,
    task_aligned_outer_corridor_penalty,
    unweighted_dynamic_prediction_danger,
)
from env.terrain import clear_static_obs_bounds, get_static_obs_bounds

from omegaconf import DictConfig


_EVIS_NOISE_FLOAT_FIELDS = (
    "sigma_threshold",
    "on_off_ratio",
    "refractory_s",
    "leak_rate_hz",
    "shot_rate_hz",
    "hot_pixel_frac",
    "hot_pixel_rate_hz",
    "intensity_scale",
    "min_threshold",
    "cutoff_hz",
    "bandwidth_floor",
)


def _build_evis_noise_config(event_cfg) -> tuple[Any, str]:
    """Build the EVIS noise configuration."""
    noise_root = event_cfg.get("noise", None) if event_cfg is not None else None
    if noise_root is None:
        raise ValueError("event.noise is required for formal training.")
    profile_name = str(noise_root.get("profile", "")).strip().lower()
    if profile_name != "render50_stress":
        raise ValueError(
            f"Formal training requires event.noise.profile='render50_stress', got {profile_name!r}."
        )
    profile_cfg = noise_root
    missing = [field for field in _EVIS_NOISE_FLOAT_FIELDS if profile_cfg.get(field, None) is None]
    if missing:
        raise ValueError(f"event.noise profile {profile_name!r} is missing fields: {missing}.")
    values = {field: float(profile_cfg.get(field)) for field in _EVIS_NOISE_FLOAT_FIELDS}
    non_finite = [name for name, value in values.items() if not math.isfinite(value)]
    if non_finite:
        raise ValueError(
            f"event.noise profile {profile_name!r} has non-finite fields: {non_finite}."
        )
    for name in (
        "sigma_threshold",
        "refractory_s",
        "leak_rate_hz",
        "shot_rate_hz",
        "hot_pixel_rate_hz",
        "cutoff_hz",
    ):
        if values[name] < 0.0:
            raise ValueError(f"event.noise.{name} must be non-negative.")
    for name in ("on_off_ratio", "intensity_scale", "min_threshold"):
        if values[name] <= 0.0:
            raise ValueError(f"event.noise.{name} must be positive.")
    if not 0.0 <= values["hot_pixel_frac"] <= 1.0:
        raise ValueError("event.noise.hot_pixel_frac must be inside [0,1].")
    if not 0.0 < values["bandwidth_floor"] <= 1.0:
        raise ValueError("event.noise.bandwidth_floor must be inside (0,1].")

    capture_hz = float(event_cfg.get("capture_hz", 50.0))
    update_period = float(event_cfg.get("update_period", 1.0 / capture_hz))
    for name in ("leak_rate_hz", "shot_rate_hz"):
        if values[name] * update_period > 1.0 + 1.0e-9:
            raise ValueError(
                f"event.noise.{name} * update_period exceeds one; the pinned "
                "render-rate Bernoulli model would saturate."
            )
    if (
        values["hot_pixel_frac"] > 0.0
        and values["hot_pixel_rate_hz"] * update_period > 1.0 + 1.0e-9
    ):
        raise ValueError(
            "event.noise.hot_pixel_rate_hz * update_period exceeds one; the "
            "pinned render-rate hot-pixel model would saturate."
        )
    if values["cutoff_hz"] > 0.5 * capture_hz + 1.0e-9:
        raise ValueError("event.noise.cutoff_hz exceeds the render-rate Nyquist frequency.")

    try:
        from dvs_gen.dvs import DVSNoiseCfg
    except Exception as exc:
        raise RuntimeError(
            "EVIS noise requires DVSNoiseCfg from the pinned dvs_gen checkout. "
            "Install the pinned EVIS checkout as described in README.md."
        ) from exc
    noise_cfg = DVSNoiseCfg(seed=int(noise_root.get("seed", 0)), **values)
    return noise_cfg, profile_name


class Go2NavRLEnv:
    def __init__(self, cfg: DictConfig, headless: bool = True):
        self.cfg = cfg
        construction_seed = int(cfg.get("seed", 0))
        torch.manual_seed(construction_seed)
        np.random.seed(construction_seed)
        self.device = cfg.device
        if cfg.get("env", None) is not None and cfg.env.get("num_envs", None) is not None:
            self.num_envs = int(cfg.env.num_envs)
        else:
            self.num_envs = int(cfg.num_envs)
        if cfg.get("env", None) is not None and cfg.env.get("env_spacing", None) is not None:
            self.env_spacing = float(cfg.env.env_spacing)
        elif cfg.get("env_spacing", None) is not None:
            self.env_spacing = float(cfg.env_spacing)
        else:
            self.env_spacing = 2.0
        self.max_episode_length = cfg.max_episode_length
        self.headless = headless
        self.dt = cfg.sim_dt * cfg.decimation
        self.control_hz = float(round(1.0 / self.dt))
        self.internal_camera_hz = self.control_hz
        self.internal_step_dt = self.dt
        self.control_substeps = 1
        self.reward_weights = dict(cfg.reward_weights)
        self.log_reward_components = bool(cfg.get("logging", {}).get("reward_components", True))
        self._init_boundary_ranges()
        self._init_appearance_randomization()
        self._init_go2_env()
        self._init_navigation_components()
        self._set_specs()
        self.stats = self.stats_spec.zero()
        self.common_step_counter = 0
        self.progress_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.training = True

    def _init_boundary_ranges(self) -> None:
        env_cfg = self.cfg.get("env", {})
        map_range = float(env_cfg.get("map_range", 15.0))
        self.obstacle_range = map_range
        self.spawn_edge = map_range + 4.0
        self.spawn_lateral_range = min(
            self.spawn_edge,
            max(0.0, float(env_cfg.get("spawn_lateral_range", self.spawn_edge))),
        )
        self.target_lateral_range = min(
            self.spawn_edge,
            max(0.0, float(env_cfg.get("target_lateral_range", self.spawn_edge))),
        )
        self.air_wall = map_range + 7.0
        self.map_range = [self.air_wall, self.air_wall, 4.5]

    def _init_appearance_randomization(self) -> None:
        env_cfg = self.cfg.get("env", {})
        self.appearance_enabled = bool(env_cfg.get("floor_color_enabled", False))
        self.unlit_display_colors = bool(env_cfg.get("unlit_display_colors", False))
        self.floor_color = None
        self.static_obstacle_colors = []
        self.dynamic_obstacle_colors = []
        self.appearance_sampler = None
        if not self.appearance_enabled:
            return

        stage_name = str(env_cfg.get("curriculum_stage_name", "stage"))
        self.appearance_seed = int(env_cfg.get("appearance_seed", self.cfg.get("seed", 0)))
        self.floor_color_profile = str(env_cfg.get("floor_color_profile", "fixed")).lower()
        self.obstacle_color_profile = str(env_cfg.get("obstacle_color_profile", "fixed")).lower()
        self.obstacle_low_contrast_probability = float(
            env_cfg.get("obstacle_low_contrast_probability", 0.0)
        )
        self.appearance_sampler = AppearanceColorSampler(
            seed=self.appearance_seed,
            stage_name=stage_name,
            profiles=env_cfg.get("appearance_color_profiles", {}),
            family_probabilities=env_cfg.get(
                "appearance_color_family_probs",
                {"neutral": 0.35, "warm": 0.25, "cool": 0.25, "accent": 0.15},
            ),
        )
        self.floor_color = self.appearance_sampler.sample_floor_color(
            self.floor_color_profile,
            env_cfg.get("floor_color_fixed", [0.52, 0.49, 0.43]),
        )

    def _sample_obstacle_colors(
        self,
        count: int,
        namespace: str,
    ) -> list[tuple[float, float, float]] | None:
        if self.appearance_sampler is None or self.floor_color is None:
            return None
        if namespace not in ("static", "dynamic"):
            raise ValueError(f"Unknown obstacle color namespace '{namespace}'")
        env_cfg = self.cfg.get("env", {})
        fixed_key = (
            "static_obstacle_color_fixed"
            if namespace == "static"
            else "dynamic_obstacle_color_fixed"
        )
        fixed_default = [0.18, 0.18, 0.18] if namespace == "static" else [0.25, 0.35, 0.45]
        return self.appearance_sampler.sample_obstacle_colors(
            count,
            namespace=namespace,
            profile_name=self.obstacle_color_profile,
            floor_color=self.floor_color,
            fixed_color=env_cfg.get(fixed_key, fixed_default),
            low_contrast_probability=self.obstacle_low_contrast_probability,
        )

    def _apply_terrain_colors(self) -> None:
        self.floor_style = "matte"
        if not self.appearance_enabled or self.floor_color is None:
            return

        env_cfg = self.cfg.get("env", {})
        height_threshold = float(env_cfg.get("floor_color_height_threshold", 0.05))
        match_epsilon = float(env_cfg.get("static_obstacle_color_match_epsilon", 0.06))
        bounds = np.asarray(self._static_obs_bounds_xyxy_list, dtype=np.float64)
        if len(self.static_obstacle_colors) != len(bounds):
            raise RuntimeError(
                "Static obstacle color count does not match generated bounds: "
                f"colors={len(self.static_obstacle_colors)}, bounds={len(bounds)}"
            )

        import omni.usd
        from pxr import Gf, Usd, UsdGeom, Vt

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("Cannot apply terrain colors: USD stage is not available.")

        root = stage.GetPrimAtPath("/World/ground")
        if not root.IsValid():
            raise RuntimeError("Cannot apply terrain colors: /World/ground prim is not available.")

        unlit_material = None
        if self.unlit_display_colors:
            unlit_material = define_unlit_display_color_material(
                stage,
                fallback_color=self.floor_color,
            )

        floor_gf = Gf.Vec3f(*self.floor_color)
        floor_cfg = env_cfg.floor_randomization
        texture_seed = int.from_bytes(
            hashlib.sha256(
                f"{self.appearance_seed}/{env_cfg.curriculum_stage_name}/floor".encode()
            ).digest()[:8],
            "little",
        )
        self.floor_style = select_floor_style(floor_cfg, texture_seed)
        print(f"[EFnav] Ground style={self.floor_style}, seed={texture_seed}", flush=True)
        obstacle_gf = [Gf.Vec3f(*color) for color in self.static_obstacle_colors]
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        mesh_count = 0
        colored_faces = 0
        colored_obstacle_faces = 0
        obstacle_face_counts = np.zeros(len(bounds), dtype=np.int64)

        for prim in Usd.PrimRange(root):
            if prim.GetTypeName() != "Mesh":
                continue

            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            face_counts = mesh.GetFaceVertexCountsAttr().Get()
            face_indices = mesh.GetFaceVertexIndicesAttr().Get()
            if points is None or face_counts is None or face_indices is None:
                continue

            raised_face_indices = []
            raised_centers_xy = []
            cursor = 0
            local_to_world = xform_cache.GetLocalToWorldTransform(prim)
            for face_index, face_count in enumerate(face_counts):
                face_point_ids = face_indices[cursor : cursor + face_count]
                cursor += face_count
                face_points = [points[int(point_id)] for point_id in face_point_ids]
                is_raised = max(float(point[2]) for point in face_points) > height_threshold
                if is_raised:
                    center = Gf.Vec3d(
                        sum(float(point[0]) for point in face_points) / len(face_points),
                        sum(float(point[1]) for point in face_points) / len(face_points),
                        sum(float(point[2]) for point in face_points) / len(face_points),
                    )
                    world_center = local_to_world.Transform(center)
                    raised_face_indices.append(face_index)
                    raised_centers_xy.append((float(world_center[0]), float(world_center[1])))

            colors = [floor_gf] * len(face_counts)
            if raised_face_indices:
                assignments = assign_points_to_obstacle_bounds(
                    np.asarray(raised_centers_xy, dtype=np.float64),
                    bounds,
                    epsilon=match_epsilon,
                )
                for face_index, obstacle_index in zip(raised_face_indices, assignments):
                    colors[face_index] = obstacle_gf[int(obstacle_index)]
                    obstacle_face_counts[int(obstacle_index)] += 1
                colored_obstacle_faces += len(raised_face_indices)

            if not colors:
                continue

            display_color = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform)
            if self.floor_style != "matte":
                counts = np.asarray(face_counts, dtype=np.int64)
                vertices = np.asarray(points)[np.asarray(face_indices)]
                starts = np.cumsum(counts) - counts
                centers = np.add.reduceat(vertices, starts, axis=0) / counts[:, None]
                transform = np.asarray(local_to_world)
                xy = centers @ transform[:3, :2] + transform[3, :2]
                gain = floor_gain(xy, self.floor_style, texture_seed, floor_cfg)
                rgb = np.clip(gain[:, None] * self.floor_color, 0, 1).astype(np.float32)
                if raised_face_indices:
                    rgb[raised_face_indices] = np.asarray(self.static_obstacle_colors)[assignments]
                display_color.Set(Vt.Vec3fArray.FromNumpy(rgb))
            else:
                display_color.Set(Vt.Vec3fArray(colors))
            if unlit_material is not None:
                bind_material_to_prim(prim, unlit_material)
            mesh_count += 1
            colored_faces += len(colors)

        if mesh_count == 0:
            raise RuntimeError("Cannot apply terrain colors: no mesh found under /World/ground.")
        missing_obstacles = np.where(obstacle_face_counts == 0)[0]
        if len(missing_obstacles) > 0:
            raise RuntimeError(
                "Generated static obstacles were not matched to terrain faces. "
                f"missing_indices={missing_obstacles[:16].tolist()}"
            )

        print(
            "[Go2NavRL] Applied terrain face colors: "
            f"appearance_seed={self.appearance_seed}, "
            f"floor_profile={self.floor_color_profile}, "
            f"obstacle_profile={self.obstacle_color_profile}, "
            f"floor={tuple(round(c, 3) for c in self.floor_color)}, "
            f"static_colors={len(self.static_obstacle_colors)}, "
            f"unlit_display_colors={self.unlit_display_colors}, "
            f"meshes={mesh_count}, faces={colored_faces}, "
            f"obstacle_faces={colored_obstacle_faces}"
        )

    def _init_go2_env(self):
        from go2.go2_env import Go2NavSimCfg, Go2RSLEnvCfg

        go2_env_cfg = Go2RSLEnvCfg()
        go2_env_cfg.seed = int(self.cfg.get("seed", 0))
        self.requested_static_obs_num = None
        self.applied_static_obs_num = None

        sim_device = self.device
        if self.cfg.get("sim", None) is not None and self.cfg.sim.get("device", None) is not None:
            sim_device = str(self.cfg.sim.device)
        if hasattr(go2_env_cfg, "sim") and hasattr(go2_env_cfg.sim, "device"):
            go2_env_cfg.sim.device = sim_device
        if hasattr(go2_env_cfg, "sim") and hasattr(go2_env_cfg.sim, "dt"):
            go2_env_cfg.sim.dt = float(self.cfg.sim_dt)

        go2_env_cfg.scene = Go2NavSimCfg(num_envs=self.num_envs, env_spacing=self.env_spacing)

        if (
            self.cfg.get("env", None) is not None
            and self.cfg.env.get("num_obstacles", None) is not None
        ):
            num_obstacles = int(self.cfg.env.num_obstacles)
            terrain_seed = int(self.cfg.seed)
            self.requested_static_obs_num = num_obstacles
            terrain = getattr(go2_env_cfg.scene, "terrain", None)
            terrain_gen = (
                getattr(terrain, "terrain_generator", None) if terrain is not None else None
            )
            sub_terrains = (
                getattr(terrain_gen, "sub_terrains", None) if terrain_gen is not None else None
            )
            if sub_terrains is None or "obstacles" not in sub_terrains:
                if num_obstacles > 0:
                    raise RuntimeError(
                        "Static obstacles were requested, but "
                        "terrain_generator.sub_terrains['obstacles'] "
                        "is not available. Check the terrain configuration before training."
                    )
            else:
                sub_terrains["obstacles"].num_obstacles = num_obstacles
                terrain_gen.seed = terrain_seed
                sub_terrains["obstacles"].seed = terrain_seed
                self.static_terrain_seed = terrain_seed
                self.applied_static_obs_num = int(sub_terrains["obstacles"].num_obstacles)
        event_cfg = self.cfg.get("event", None)
        if event_cfg and event_cfg.get("enabled", False):
            self.internal_camera_hz = float(event_cfg.get("capture_hz", self.control_hz))
        else:
            self.internal_camera_hz = self.control_hz

        if self.internal_camera_hz < self.control_hz:
            raise ValueError(
                f"internal_camera_hz ({self.internal_camera_hz}) "
                f"must be >= control_hz ({self.control_hz})"
            )

        substep_ratio = self.internal_camera_hz / self.control_hz
        rounded_ratio = round(substep_ratio)
        if abs(substep_ratio - rounded_ratio) > 1e-6:
            raise ValueError(
                "internal_camera_hz must be an integer multiple of control_hz. "
                f"Got internal_camera_hz={self.internal_camera_hz}, control_hz={self.control_hz}"
            )
        self.control_substeps = max(int(rounded_ratio), 1)

        go2_env_cfg.decimation = math.ceil(1.0 / go2_env_cfg.sim.dt / self.internal_camera_hz)
        self.internal_step_dt = go2_env_cfg.decimation * go2_env_cfg.sim.dt
        go2_env_cfg.sim.render_interval = go2_env_cfg.decimation

        sensor_update_period = go2_env_cfg.decimation * go2_env_cfg.sim.dt
        rgb_cfg = self.cfg.get("rgb", None)
        policy_rgb_hz = (
            float(rgb_cfg.get("capture_hz", min(self.control_hz, 10.0)))
            if rgb_cfg
            else self.control_hz
        )
        rgb_update_period = 1.0 / max(policy_rgb_hz, 1e-6)
        event_update_period = (
            float(event_cfg.get("update_period", 1.0 / self.internal_camera_hz))
            if event_cfg
            else 0.0
        )
        event_camera_h = int(event_cfg.get("native_height", 260)) if event_cfg else 260
        event_camera_w = int(event_cfg.get("native_width", 346)) if event_cfg else 346
        rgb_camera_h = int(rgb_cfg.get("native_height", 120)) if rgb_cfg else 120
        rgb_camera_w = int(rgb_cfg.get("native_width", 160)) if rgb_cfg else 160
        if min(event_camera_h, event_camera_w, rgb_camera_h, rgb_camera_w) <= 0:
            raise ValueError(
                "Event/RGB native camera dimensions must all be positive: "
                f"event={event_camera_w}x{event_camera_h}, "
                f"rgb={rgb_camera_w}x{rgb_camera_h}."
            )
        if event_cfg and bool(event_cfg.get("enabled", False)):
            if (event_camera_w, event_camera_h) != (346, 260):
                raise ValueError(
                    "Formal Event transport is fixed at 346x260, got "
                    f"{event_camera_w}x{event_camera_h}."
                )
            if (rgb_camera_w, rgb_camera_h) != (160, 120):
                raise ValueError(
                    f"Formal RGB transport is fixed at 160x120, got {rgb_camera_w}x{rgb_camera_h}."
                )

        if event_cfg and bool(event_cfg.get("enabled", False)):
            self._evis_noise_cfg, self._evis_noise_profile = _build_evis_noise_config(event_cfg)
        else:
            self._evis_noise_cfg, self._evis_noise_profile = None, "off"

        def apply_camera_geometry(camera_cfg, stream_cfg, stream_name: str) -> None:
            if camera_cfg is None or stream_cfg is None:
                return
            position = tuple(float(v) for v in stream_cfg.get("position_m", camera_cfg.offset.pos))
            rotation = tuple(
                float(v) for v in stream_cfg.get("quaternion_wxyz", camera_cfg.offset.rot)
            )
            if len(position) != 3 or len(rotation) != 4:
                raise ValueError(
                    f"{stream_name} camera extrinsics require position[3] and quaternion_wxyz[4]."
                )
            if not all(math.isfinite(value) for value in position + rotation):
                raise ValueError(
                    f"{stream_name} camera extrinsics must contain only finite values."
                )
            rotation_norm = math.sqrt(sum(value * value for value in rotation))
            if not math.isclose(rotation_norm, 1.0, rel_tol=0.0, abs_tol=1.0e-5):
                raise ValueError(
                    f"{stream_name} camera quaternion must be unit length, "
                    f"got norm={rotation_norm:.8f}."
                )
            horizontal_fov_deg = float(stream_cfg.get("horizontal_fov_deg", 90.0))
            if not 1.0 < horizontal_fov_deg < 179.0:
                raise ValueError(f"{stream_name} horizontal FOV is invalid: {horizontal_fov_deg}")
            aperture = float(camera_cfg.spawn.horizontal_aperture)
            camera_cfg.offset.pos = position
            camera_cfg.offset.rot = rotation
            camera_cfg.spawn.focal_length = aperture / (
                2.0 * math.tan(math.radians(horizontal_fov_deg) * 0.5)
            )

        apply_camera_geometry(
            getattr(go2_env_cfg.scene, "front_event_camera", None),
            event_cfg,
            "Event",
        )
        apply_camera_geometry(
            getattr(go2_env_cfg.scene, "front_rgb_camera", None),
            rgb_cfg,
            "RGB",
        )
        if event_cfg and rgb_cfg and bool(event_cfg.get("enabled", False)):
            event_rot = np.asarray(event_cfg.get("quaternion_wxyz"), dtype=np.float64)
            rgb_rot = np.asarray(rgb_cfg.get("quaternion_wxyz"), dtype=np.float64)
            event_fov = float(event_cfg.get("horizontal_fov_deg"))
            rgb_fov = float(rgb_cfg.get("horizontal_fov_deg"))
            if not np.allclose(event_rot, rgb_rot, atol=1.0e-9, rtol=0.0):
                raise ValueError(
                    "Event and RGB camera orientations must match for the frozen fusion contract."
                )
            if abs(event_fov - rgb_fov) > 1.0e-9:
                raise ValueError(
                    "Event and RGB horizontal FOV must match for the frozen fusion contract."
                )
        if (
            hasattr(go2_env_cfg.scene, "height_scanner")
            and go2_env_cfg.scene.height_scanner is not None
        ):
            go2_env_cfg.scene.height_scanner.update_period = sensor_update_period
        if (
            hasattr(go2_env_cfg.scene, "front_event_camera")
            and go2_env_cfg.scene.front_event_camera is not None
        ):
            event_camera_cfg = go2_env_cfg.scene.front_event_camera
            event_camera_cfg.height = event_camera_h
            event_camera_cfg.width = event_camera_w
            event_camera_cfg.update_period = event_update_period
            if event_cfg is not None:
                event_camera_cfg.threshold = float(event_cfg.get("threshold", 0.15))
                event_camera_cfg.event_source = str(event_cfg.get("source", "hdr")).lower()
                event_camera_cfg.enable_warp = False
                event_camera_cfg.gui_preview = False
                event_camera_cfg.noise = self._evis_noise_cfg
                event_camera_cfg.motion_blur = None
        if (
            hasattr(go2_env_cfg.scene, "front_rgb_camera")
            and go2_env_cfg.scene.front_rgb_camera is not None
        ):
            go2_env_cfg.scene.front_rgb_camera.height = rgb_camera_h
            go2_env_cfg.scene.front_rgb_camera.width = rgb_camera_w
            go2_env_cfg.scene.front_rgb_camera.update_period = rgb_update_period
        if (
            hasattr(go2_env_cfg.scene, "front_camera")
            and go2_env_cfg.scene.front_camera is not None
        ):
            go2_env_cfg.scene.front_camera.update_period = sensor_update_period
        if not (event_cfg and event_cfg.get("enabled", False)):
            for camera_name in ("front_event_camera", "front_rgb_camera", "front_camera"):
                if hasattr(go2_env_cfg.scene, camera_name):
                    setattr(go2_env_cfg.scene, camera_name, None)

        init_base_vel_cmd(self.num_envs, device=self.device)

        clear_static_obs_bounds()

        self.go2_env, self.low_level_policy = get_rsl_rough_policy(
            go2_env_cfg,
            policy_device=self.device,
        )
        unwrapped_env = self.go2_env.unwrapped
        unwrapped_env.spawn_edge = self.spawn_edge
        unwrapped_env.spawn_lateral_range = self.spawn_lateral_range

        self.scene = self.go2_env.unwrapped.scene
        self.robot = self.scene["unitree_go2"]
        self.locomotion_metadata = {
            "controller": "navgo2",
            "velocity_limits": [
                float(self.cfg.limits.vx_max),
                float(self.cfg.limits.vy_max),
                float(self.cfg.limits.yaw_rate_max),
            ],
            "control_dt": float(self.internal_step_dt),
        }
        print(f"[Locomotion] {self.locomotion_metadata}", flush=True)

        if event_cfg and bool(event_cfg.get("enabled", False)):
            self._hide_policy_robot_visuals()
        else:
            print("[Go2NavRL] Policy cameras disabled; robot visual isolation is unnecessary")

        # Isaac Lab copies the terrain config, so generated bounds are stored separately.
        self._static_obs_bounds_xyxy_list = get_static_obs_bounds()
        generated_static_obs_num = len(self._static_obs_bounds_xyxy_list)
        static_bounds = np.asarray(
            self._static_obs_bounds_xyxy_list,
            dtype=np.float64,
        ).reshape(-1, 4)
        self.static_layout_hash = hashlib.sha256(
            np.round(static_bounds, decimals=6).tobytes()
        ).hexdigest()[:16]
        print(
            "[StaticObs] "
            f"terrain_seed={getattr(self, 'static_terrain_seed', None)}, "
            f"count={generated_static_obs_num}, "
            f"layout_hash={self.static_layout_hash}",
            flush=True,
        )
        if (
            self.requested_static_obs_num is not None
            and self.requested_static_obs_num > 0
            and generated_static_obs_num == 0
        ):
            raise RuntimeError(
                f"Static obstacles were requested ({self.requested_static_obs_num}), "
                "but no static obstacle bounds were generated."
            )
        if (
            self.requested_static_obs_num is not None
            and generated_static_obs_num != self.requested_static_obs_num
        ):
            print(
                f"[StaticObs WARN] requested_num_obstacles={self.requested_static_obs_num} "
                f"but generated_num_obstacles={generated_static_obs_num}"
            )
        sampled_static_colors = self._sample_obstacle_colors(generated_static_obs_num, "static")
        self.static_obstacle_colors = sampled_static_colors or []
        self._apply_terrain_colors()

        self.go2_obs, _ = self.go2_env.reset()

    def _validate_static_obstacle_bounds(self) -> None:
        bounds = self.static_obs_bounds_tensor
        if bounds.ndim != 2 or bounds.shape[-1] != 4:
            raise RuntimeError(
                f"Static obstacle bounds must have shape [N, 4], got {tuple(bounds.shape)}"
            )
        if bounds.shape[0] == 0:
            return
        if not bool(torch.isfinite(bounds).all().item()):
            raise RuntimeError("Static obstacle bounds contain NaN or Inf values.")
        valid_rects = (bounds[:, 0] < bounds[:, 2]) & (bounds[:, 1] < bounds[:, 3])
        if not bool(valid_rects.all().item()):
            bad_ids = torch.where(~valid_rects)[0][:8].detach().cpu().tolist()
            raise RuntimeError(
                "Static obstacle bounds contain invalid rectangles "
                f"(expected x_min < x_max and y_min < y_max). bad_indices={bad_ids}"
            )

    def _get_base_contact_mask(self, force_threshold: float = None) -> torch.Tensor:
        if force_threshold is None:
            force_threshold = getattr(self, "base_contact_force_thresh", 1.0)

        if not hasattr(self.scene, "sensors"):
            raise RuntimeError("Scene exposes no sensor registry for base-contact detection.")

        sensor = self.scene.sensors.get("base_contact_forces")
        if sensor is None or getattr(sensor, "data", None) is None:
            raise RuntimeError("base_contact_forces sensor is missing or uninitialized.")

        forces = getattr(sensor.data, "net_forces_w", None)
        if forces is None:
            forces = getattr(sensor.data, "force_matrix_w", None)
        if forces is None or forces.numel() == 0:
            raise RuntimeError("base_contact_forces contains no force data.")

        if forces.ndim == 2 and forces.shape[-1] == 3:
            force_norm = forces.norm(dim=-1)
        else:
            force_norm = forces.reshape(self.num_envs, -1, 3).norm(dim=-1).amax(dim=1)

        return force_norm > force_threshold

    def _get_fall_state(self):
        robot_height = self.robot.data.root_pos_w[:, 2]
        base_up_z = self._quat_to_base_up_z(self.robot.data.root_quat_w).clamp(-1.0, 1.0)
        tilt_deg = torch.rad2deg(torch.acos(base_up_z))
        base_contact = self._get_base_contact_mask()
        is_height_too_low = robot_height < self.fall_height_thresh
        is_tilted_over = tilt_deg > self.fall_tilt_thresh_deg
        is_fallen_now = base_contact | is_height_too_low | is_tilted_over

        return {
            "robot_height": robot_height,
            "base_up_z": base_up_z,
            "tilt_deg": tilt_deg,
            "base_contact": base_contact,
            "is_height_too_low": is_height_too_low,
            "is_tilted_over": is_tilted_over,
            "is_fallen_now": is_fallen_now,
        }

    def _init_navigation_components(self):
        event_cfg = self.cfg.get("event", None)
        rgb_cfg = self.cfg.get("rgb", None)
        event_obs_cfg = event_cfg.get("observation", {}) if event_cfg else {}
        self._rgb_camera_name = (
            str(rgb_cfg.get("camera_name", "front_rgb_camera")) if rgb_cfg else "front_rgb_camera"
        )
        self._event_camera_name = (
            str(event_cfg.get("camera_name", "front_event_camera"))
            if event_cfg
            else "front_event_camera"
        )
        self._rgb_obs_h = int(rgb_cfg.get("observation_height", 120)) if rgb_cfg else 120
        self._rgb_obs_w = int(rgb_cfg.get("observation_width", 160)) if rgb_cfg else 160
        self._event_obs_h = int(event_obs_cfg.get("height", 120))
        self._event_obs_w = int(event_obs_cfg.get("width", 160))
        self._event_channels = int(event_obs_cfg.get("channels", 2))
        self._rgb_channels = 3
        if (self._rgb_obs_w, self._rgb_obs_h) != (160, 120):
            raise ValueError(
                "Formal RGB observation is fixed at 160x120, got "
                f"{self._rgb_obs_w}x{self._rgb_obs_h}."
            )
        if (self._event_obs_w, self._event_obs_h) != (160, 120):
            raise ValueError(
                "Formal Event observation is fixed at 160x120, got "
                f"{self._event_obs_w}x{self._event_obs_h}."
            )
        self._init_rgb_light_augmentation(rgb_cfg)
        self._event_stale_after_s = float(event_cfg.get("stale_after_s", 0.1)) if event_cfg else 0.1
        self._rgb_stale_after_s = float(rgb_cfg.get("stale_after_s", 0.5)) if rgb_cfg else 0.5

        policy_rgb_hz = float(rgb_cfg.get("capture_hz", 10)) if rgb_cfg else 10
        control_hz = getattr(self, "control_hz", 50.0)
        if abs(policy_rgb_hz - 10.0) > 1.0e-6:
            raise ValueError(f"Formal RGB capture rate is fixed at 10 Hz, got {policy_rgb_hz}.")
        rgb_ratio = control_hz / policy_rgb_hz
        if abs(rgb_ratio - round(rgb_ratio)) > 1.0e-6:
            raise ValueError(
                "Policy frequency must be an integer multiple of RGB frequency: "
                f"policy={control_hz}Hz, rgb={policy_rgb_hz}Hz."
            )
        self._rgb_update_interval = max(int(round(rgb_ratio)), 1)
        self._rgb_step_counter = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device if torch.cuda.is_available() else "cpu",
        )
        with torch.device(self.device):
            self.target_pos = torch.zeros(self.num_envs, 3)
            self.target_dir = torch.zeros(self.num_envs, 3)
            self.goal_yaw = torch.zeros(self.num_envs)
            self.last_action = torch.zeros(self.num_envs, 3)
            self.initial_distance = torch.zeros(self.num_envs)
            self.prev_dynamic_prediction_risk = torch.zeros(self.num_envs)
            self.dynamic_prediction_history_valid = torch.zeros(
                self.num_envs,
                dtype=torch.bool,
            )
            self.penalty_smooth = torch.zeros(self.num_envs)
            self.reward = torch.zeros(self.num_envs, 1)
            self.terminated = torch.zeros(self.num_envs, 1, dtype=torch.bool)
            self.truncated = torch.zeros(self.num_envs, 1, dtype=torch.bool)
            sensor_cfg = self.cfg.sensor
            obstacle_distance_cap = float(sensor_cfg.obstacle_distance_cap)
            self._current_static_clearance_dist = None
            self.static_collision = torch.zeros(self.num_envs, dtype=torch.bool)
            self.dynamic_collision = torch.zeros(self.num_envs, dtype=torch.bool)
            self.base_contact = torch.zeros(self.num_envs, dtype=torch.bool)

            self.rgb_obs = torch.zeros(
                self.num_envs, self._rgb_channels, self._rgb_obs_h, self._rgb_obs_w
            )
            self.rgb_light_gain = torch.ones(self.num_envs)
            self.event_obs = torch.zeros(
                self.num_envs, self._event_channels, self._event_obs_h, self._event_obs_w
            )
            self.event_age_s = torch.full((self.num_envs, 1), self._event_stale_after_s)
            self.event_valid_flag = torch.zeros(self.num_envs, 1)
            self.event_new_flag = torch.zeros(self.num_envs, 1)
            self.event_generation_ids = torch.zeros(self.num_envs, 1, dtype=torch.int64)
            self.event_density = torch.zeros(self.num_envs, 1)
            self.rgb_age_s = torch.full((self.num_envs, 1), self._rgb_stale_after_s)
            self.rgb_valid_flag = torch.zeros(self.num_envs, 1)
            self.rgb_new_flag = torch.zeros(self.num_envs, 1)

        self.obstacle_distance_cap = obstacle_distance_cap
        self.robot_footprint_half_length = 0.35
        self.robot_footprint_half_width = 0.175
        self.static_separation_warning_range = 0.70
        self.static_separation_hard_margin = 0.30
        self.static_separation_warning_max = 0.20
        self.static_separation_hard_max = 6.0
        self.dynamic_separation_margin = 0.35
        self.dynamic_separation_warning_range = 0.70
        self.dynamic_separation_warning_max = 0.20 / 1.5
        self.dynamic_prediction_times = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
        self.dynamic_prediction_far_times = (0.8, 1.0, 1.2)
        self.dynamic_prediction_far_weight = float(self.cfg.env_dyn.prediction_far_weight)
        if not 0.0 <= self.dynamic_prediction_far_weight <= 1.0:
            raise ValueError("env_dyn.prediction_far_weight must be in [0, 1]")
        self.dynamic_prediction_safe_clearance = 0.60
        self.dynamic_prediction_risk_change_scale = 2.0
        self.dynamic_prediction_risk_hold_scale = 0.50
        self.base_contact_force_thresh = float(self.cfg.env.get("base_contact_force_thresh", 1.0))
        self.fall_height_thresh = float(self.cfg.env.get("fall_height_thresh", 0.20))
        self.fall_tilt_thresh_deg = float(self.cfg.env.get("fall_tilt_thresh_deg", 60.0))

        static_obs_bounds_xyxy_list = getattr(self, "_static_obs_bounds_xyxy_list", [])
        if len(static_obs_bounds_xyxy_list) > 0:
            self.static_obs_bounds_tensor = torch.tensor(
                static_obs_bounds_xyxy_list,
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self.static_obs_bounds_tensor = torch.zeros(
                (0, 4), dtype=torch.float32, device=self.device
            )
        self.static_obs_num = int(self.static_obs_bounds_tensor.shape[0])
        self._validate_static_obstacle_bounds()

        if self.cfg.env_dyn.num_obstacles > 0:
            self._init_dynamic_obstacles()

        self.event_enabled = bool(event_cfg is not None and event_cfg.get("enabled", False))
        if self.event_enabled:
            self._init_event_backend(event_cfg)

    def _hide_policy_robot_visuals(self) -> None:
        """Hide robot meshes from cameras while preserving physics."""
        isolation_cfg = self.cfg.get("visual_isolation", {})
        if not bool(isolation_cfg.get("enabled", True)):
            raise RuntimeError(
                "Policy robot visual isolation is disabled. Formal multi-environment "
                "RGB/Event training would contain cross-environment robot leakage."
            )

        import omni.usd
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("Cannot isolate Go2 visuals: USD stage is unavailable.")

        expected_robot_paths = [f"/World/envs/env_{env_id}/Go2" for env_id in range(self.num_envs)]
        robot_roots = []
        missing_robot_roots = []
        for path in expected_robot_paths:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                missing_robot_roots.append(path)
            else:
                robot_roots.append(prim)
        if missing_robot_roots:
            raise RuntimeError(
                "Cannot verify Go2 visual isolation roots for every environment. "
                f"found={len(robot_roots)}/{self.num_envs}, "
                f"missing={missing_robot_roots[:8]}"
            )

        representative_gprim_count = sum(
            1
            for prim in Usd.PrimRange(
                robot_roots[0],
                Usd.TraverseInstanceProxies(),
            )
            if prim.IsA(UsdGeom.Gprim)
        )
        total_gprim_count = representative_gprim_count * len(robot_roots)
        if total_gprim_count <= 0:
            raise RuntimeError(
                "Go2 visual isolation found no renderable Gprims even when traversing "
                "USD instance proxies. Refusing to continue without verifiable geometry."
            )

        for root in robot_roots:
            UsdGeom.Imageable(root).MakeInvisible()

        leaked = []
        for root in robot_roots:
            visibility = UsdGeom.Imageable(root).ComputeVisibility()
            if visibility != UsdGeom.Tokens.invisible:
                leaked.append(str(root.GetPath()))
        if leaked:
            raise RuntimeError(
                f"Failed to hide all Go2 render geometry. visible_roots={leaked[:8]}"
            )
        print(
            "[Go2NavRL] Policy visual isolation active: "
            f"hidden_roots={len(robot_roots)}, hidden_gprims={total_gprim_count}"
        )

    def _init_dynamic_obstacles(self):
        """Create dynamic obstacle manager and visual prims."""
        num_dyn_obs = self.cfg.env_dyn.num_obstacles

        vel_range = list(self.cfg.env_dyn.get("vel_range", [0.5, 1.5]))
        local_range = list(self.cfg.env_dyn.get("local_range", [3.0, 3.0]))
        enable_vis = bool(self.cfg.env_dyn.get("enable_visualization", True))
        if not enable_vis:
            raise RuntimeError(
                "Dynamic obstacles are enabled, but env_dyn.enable_visualization is false. "
                "After removing privileged dynamic-obstacle "
                "inputs, dynamic obstacles must be visible "
                "to the RGB/Event policy cameras."
            )
        max_obs_width = self.cfg.env_dyn.get("max_obs_width", 1.0)
        max_obs_height = self.cfg.env_dyn.get("max_obs_height", 2.0)
        height_ranges = dict(self.cfg.env_dyn.get("height_ranges", {}))
        shape_probs = dict(self.cfg.env_dyn.get("shape_probs", DEFAULT_SHAPE_PROBS))
        cylinder_size_range = list(
            self.cfg.env_dyn.get("cylinder_size_range", [0.25, max_obs_width])
        )
        cuboid_size_x_range = list(self.cfg.env_dyn.get("cuboid_size_x_range", [0.5, 1.2]))
        cuboid_size_y_range = list(self.cfg.env_dyn.get("cuboid_size_y_range", [0.3, 0.8]))
        person_size_range = list(self.cfg.env_dyn.get("person_size_range", [0.35, 0.55]))
        regular_box_size_x_range = list(
            self.cfg.env_dyn.get("regular_box_size_x_range", [0.35, 0.75])
        )
        regular_box_size_y_range = list(
            self.cfg.env_dyn.get("regular_box_size_y_range", [0.25, 0.55])
        )
        cart_size_x_range = list(self.cfg.env_dyn.get("cart_size_x_range", [0.65, 1.00]))
        cart_size_y_range = list(self.cfg.env_dyn.get("cart_size_y_range", [0.35, 0.60]))
        thin_plate_long_range = list(self.cfg.env_dyn.get("thin_plate_long_range", [0.80, 1.20]))
        thin_plate_short_range = list(self.cfg.env_dyn.get("thin_plate_short_range", [0.06, 0.15]))
        thin_rod_size_range = list(self.cfg.env_dyn.get("thin_rod_size_range", [0.08, 0.16]))
        small_pillar_size_range = list(
            self.cfg.env_dyn.get("small_pillar_size_range", [0.15, 0.30])
        )

        spawn_range = [self.obstacle_range, self.obstacle_range]
        visual_colors = self._sample_obstacle_colors(num_dyn_obs, "dynamic")
        self.dynamic_obstacle_colors = visual_colors or []

        self.dyn_obs_manager = DynamicObstacleManager(
            num_obstacles=num_dyn_obs,
            spawn_range=spawn_range,
            vel_range=tuple(vel_range),
            local_range=local_range,
            sim_dt=self.dt,
            device=self.device,
            enable_visualization=enable_vis,
            max_obs_width=max_obs_width,
            max_obs_height=max_obs_height,
            height_ranges=height_ranges,
            shape_probs=shape_probs,
            cylinder_size_range=cylinder_size_range,
            cuboid_size_x_range=cuboid_size_x_range,
            cuboid_size_y_range=cuboid_size_y_range,
            person_size_range=person_size_range,
            regular_box_size_x_range=regular_box_size_x_range,
            regular_box_size_y_range=regular_box_size_y_range,
            cart_size_x_range=cart_size_x_range,
            cart_size_y_range=cart_size_y_range,
            thin_plate_long_range=thin_plate_long_range,
            thin_plate_short_range=thin_plate_short_range,
            thin_rod_size_range=thin_rod_size_range,
            small_pillar_size_range=small_pillar_size_range,
            visual_colors=visual_colors,
            unlit_display_colors=self.unlit_display_colors,
        )

        self.dyn_obs_manager.create_obstacles()

        self.dyn_obs_state = self.dyn_obs_manager.dyn_obs_state
        self.dyn_obs_pos = self.dyn_obs_manager.dyn_obs_pos
        self.dyn_obs_goal = self.dyn_obs_manager.dyn_obs_goal
        self.dyn_obs_origin = self.dyn_obs_manager.dyn_obs_origin
        self.dyn_obs_vel = self.dyn_obs_manager.dyn_obs_vel
        self.dyn_obs_size = self.dyn_obs_manager.dyn_obs_size
        self.dyn_obs_height = self.dyn_obs_manager.dyn_obs_height
        self.dyn_obs_shape_type = self.dyn_obs_manager.dyn_obs_shape_type

    def _init_event_backend(self, event_cfg):
        """Initialize the official EVIS camera and its online tensor sink."""
        backend_name = str(event_cfg.get("backend", "evis_official")).lower()
        temporal_mode = str(event_cfg.get("temporal_mode", "render_50")).lower()
        source = str(event_cfg.get("source", "hdr")).lower()
        if backend_name != "evis_official":
            raise ValueError(
                f"Unsupported event backend '{backend_name}'. Expected 'evis_official'."
            )
        if temporal_mode != "render_50":
            raise ValueError(
                f"Unsupported production temporal_mode '{temporal_mode}'. "
                "The initial official-EVIS integration intentionally freezes render_50."
            )
        if source != "hdr":
            raise ValueError(
                "Official EVIS production mode requires "
                "source='hdr'; silent LDR fallback is disabled."
            )
        capture_hz = float(event_cfg.get("capture_hz", self.control_hz))
        update_period = float(event_cfg.get("update_period", 1.0 / capture_hz))
        if abs(capture_hz - 50.0) > 1.0e-6:
            raise ValueError(f"Formal Event capture rate is fixed at 50 Hz, got {capture_hz}.")
        if abs(capture_hz - self.control_hz) > 1.0e-6:
            raise ValueError(
                "Official EVIS render_50 requires Event capture and policy rates to match exactly: "
                f"event={capture_hz}Hz, policy={self.control_hz}Hz."
            )
        if abs(update_period - 1.0 / capture_hz) > 1.0e-9:
            raise ValueError(
                f"event.update_period={update_period} is inconsistent with capture_hz={capture_hz}."
            )

        observation_cfg = event_cfg.get("observation", {})
        if int(observation_cfg.get("channels", 2)) != 2:
            raise ValueError(
                "Official EVIS production representation must contain exactly ON/OFF channels."
            )
        if str(observation_cfg.get("downsample", "scatter_sum")) != "scatter_sum":
            raise ValueError("Official EVIS requires count-preserving scatter_sum downsampling.")
        if str(observation_cfg.get("normalization", "fixed_log1p")) != "fixed_log1p":
            raise ValueError("Official EVIS requires fixed_log1p normalization.")
        upstream_cfg = event_cfg.get("upstream", {})
        if bool(upstream_cfg.get("require_install", True)):
            try:
                import dvs_gen
            except Exception as exc:
                raise RuntimeError(
                    "The pinned EVIS source is not installed in the Isaac Lab Python environment. "
                    "See the pinned EVIS setup in README.md. "
                    f"Required commit={upstream_cfg.get('commit', 'unknown')}."
                ) from exc
            expected_commit = str(upstream_cfg.get("commit", "")).strip()
            package_path = Path(dvs_gen.__file__).resolve()
            source_root = next(
                (
                    candidate
                    for candidate in (package_path.parent, *package_path.parents)
                    if (candidate / ".git").exists()
                ),
                None,
            )
            if source_root is None:
                raise RuntimeError(
                    "EVIS must be an editable install from the pinned Git checkout; "
                    f"no .git metadata encloses imported package {package_path}."
                )
            try:
                import subprocess

                installed_commit = subprocess.run(
                    ["git", "-C", str(source_root), "rev-parse", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                tracked_changes = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(source_root),
                        "status",
                        "--porcelain=v1",
                        "--untracked-files=no",
                        "--ignore-submodules=untracked",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.splitlines()
            except Exception as exc:
                raise RuntimeError(
                    f"Unable to verify the EVIS Git revision at {source_root}."
                ) from exc
            if installed_commit != expected_commit:
                raise RuntimeError(
                    "EVIS installation cannot be verified against the frozen commit. "
                    f"expected={expected_commit}, actual={installed_commit}, source={source_root}. "
                    "Check the EVIS installation in README.md."
                )
            tracked_changes = [line for line in tracked_changes if line.strip()]
            if tracked_changes:
                changed_files = "\n  ".join(tracked_changes)
                raise RuntimeError(
                    "EVIS tracked working tree is dirty at the pinned commit. "
                    "Formal training requires the checked-in source exactly as committed; "
                    "untracked files are intentionally ignored. "
                    f"source={source_root}\n  {changed_files}"
                )
            print(
                "[Go2NavRL] EVIS upstream verified: "
                f"commit={installed_commit}, tracked_tree_clean=True, "
                f"source={source_root} (untracked files ignored)"
            )

        from train.event_backends import OfficialEvisCameraBackend

        processor_cfg = event_cfg.get("processor", {})
        self.event_backend = OfficialEvisCameraBackend(
            scene=self.scene,
            camera_name=self._event_camera_name,
            num_envs=self.num_envs,
            native_height=int(event_cfg.get("native_height", 260)),
            native_width=int(event_cfg.get("native_width", 346)),
            observation_height=self._event_obs_h,
            observation_width=self._event_obs_w,
            device=self.device,
            expected_window_us=int(processor_cfg.get("expected_window_us", 20_000)),
            count_clip_on=float(observation_cfg.get("count_clip_on", 9.0)),
            count_clip_off=float(observation_cfg.get("count_clip_off", 9.0)),
            post_reset_quarantine_packets=int(
                processor_cfg.get("post_reset_quarantine_packets", 0)
            ),
        )
        print(
            "[Go2NavRL] Official EVIS render_50 enabled: "
            f"camera={self._event_camera_name}, transport=tiled, source=HDR, "
            f"native={event_cfg.get('native_width', 346)}x{event_cfg.get('native_height', 260)}, "
            f"policy={self._event_obs_w}x{self._event_obs_h}, device={self.device}, "
            f"noise={self._evis_noise_profile}, "
            "post_reset_quarantine_packets="
            f"{int(processor_cfg.get('post_reset_quarantine_packets', 0))}"
        )

    def _sensor_names_for_error(self):
        sensors = getattr(self.scene, "sensors", None)
        if sensors is None or not hasattr(sensors, "keys"):
            return []
        return list(sensors.keys())

    def _require_camera_output_batch(
        self,
        camera_name: str,
        output_name: str,
        *,
        context: str,
    ) -> torch.Tensor:
        sensors = getattr(self.scene, "sensors", None)
        if sensors is None:
            raise RuntimeError(f"{context}: scene.sensors is not available.")

        camera = sensors.get(camera_name)
        if camera is None:
            raise RuntimeError(
                f"{context}: camera '{camera_name}' is not available "
                f"(available={self._sensor_names_for_error()})."
            )

        camera_data = getattr(camera, "data", None)
        output = getattr(camera_data, "output", None) if camera_data is not None else None
        data = output.get(output_name) if output is not None and hasattr(output, "get") else None
        if data is None:
            available = (
                list(output.keys()) if output is not None and hasattr(output, "keys") else []
            )
            raise RuntimeError(
                f"{context}: camera '{camera_name}' returned no '{output_name}' output. "
                f"available_outputs={available}"
            )
        self._validate_camera_batch(
            data, camera_name=camera_name, output_name=output_name, context=context
        )
        return data

    def _require_camera_rgb_batch(self, camera_name: str, context: str = "camera") -> torch.Tensor:
        return self._require_camera_output_batch(
            camera_name,
            "rgb",
            context=context,
        )

    def _validate_camera_batch(
        self,
        data: torch.Tensor,
        *,
        camera_name: str,
        output_name: str,
        context: str,
    ) -> None:
        if not hasattr(data, "shape"):
            raise RuntimeError(
                f"{context}: camera '{camera_name}' returned a "
                f"non-tensor {output_name} object: {type(data)}"
            )
        if data.ndim != 4:
            raise RuntimeError(
                f"{context}: camera '{camera_name}' {output_name} batch must be [N,H,W,C], "
                f"got shape={tuple(data.shape)}"
            )
        if data.shape[0] != self.num_envs:
            raise RuntimeError(
                f"{context}: camera '{camera_name}' {output_name} batch size mismatch, "
                f"expected {self.num_envs}, got {data.shape[0]}, shape={tuple(data.shape)}"
            )
        if data.shape[-1] < 3:
            raise RuntimeError(
                f"{context}: camera '{camera_name}' {output_name} batch needs at least 3 channels, "
                f"got shape={tuple(data.shape)}"
            )
        if data.device != torch.device(self.device):
            raise RuntimeError(
                f"{context}: camera '{camera_name}' {output_name} is on {data.device}, "
                f"but simulation/policy device is {self.device}. "
                "Raw camera tensors may not cross GPUs."
            )

    def _require_policy_observation(self, obs_dict, context: str):
        if "policy" not in obs_dict:
            keys = list(obs_dict.keys()) if hasattr(obs_dict, "keys") else []
            raise RuntimeError(
                f"{context}: observation_manager.compute() did not return 'policy'. "
                f"available_keys={keys}"
            )
        return obs_dict["policy"]

    def _update_event_frame(self):
        """Process one official EVIS capture at the current simulation time."""
        if not self.event_enabled:
            return

        sim_time_s = float(self.go2_env.unwrapped.sim.current_time)
        try:
            packet = self.event_backend.capture(sim_time_s)
        except Exception as exc:
            raise RuntimeError(
                "Official EVIS event capture failed at "
                f"sim_time_s={sim_time_s:.9f}, camera={self._event_camera_name!r}."
            ) from exc

        new_ids = torch.where(packet.is_new.squeeze(-1))[0]
        if new_ids.numel() > 0:
            self.event_obs[new_ids] = packet.observation[new_ids]
            self.event_age_s[new_ids] = 0.0
        self.event_valid_flag.copy_(packet.valid.to(dtype=self.event_valid_flag.dtype))
        self.event_new_flag.copy_(packet.is_new.to(dtype=self.event_new_flag.dtype))
        self.event_generation_ids.copy_(packet.generation_id)
        self.event_density.copy_(packet.density)

    @staticmethod
    def _as_gain_range(value, name: str) -> tuple[float, float]:
        if value is None or len(value) != 2:
            raise ValueError(f"{name} must contain exactly two values, got {value}")
        low = float(value[0])
        high = float(value[1])
        if low < 0.0 or high < 0.0 or high < low:
            raise ValueError(f"{name} must satisfy 0 <= low <= high, got {value}")
        return low, high

    def _init_rgb_light_augmentation(self, rgb_cfg) -> None:
        self._rgb_light_aug_enabled = False
        self._rgb_light_profile_name = "none"
        self._rgb_light_probs = (1.0, 0.0, 0.0)
        self._rgb_light_dark_gain_range = (1.0, 1.0)
        self._rgb_light_bright_gain_range = (1.0, 1.0)

        light_cfg = rgb_cfg.get("light_augmentation", None) if rgb_cfg else None
        if light_cfg is None or not bool(light_cfg.get("enabled", False)):
            return

        profile_name = str(light_cfg.get("profile", "none"))
        profiles = light_cfg.get("profiles", None)
        if profiles is None or profile_name not in profiles:
            raise ValueError(
                f"Unknown rgb_light_aug profile '{profile_name}'. "
                "Add it under rgb.light_augmentation.profiles."
            )

        profile_cfg = profiles[profile_name]
        normal_prob = float(profile_cfg.get("normal_prob", 1.0))
        dark_prob = float(profile_cfg.get("dark_prob", 0.0))
        bright_prob = float(profile_cfg.get("bright_prob", 0.0))
        if normal_prob < 0.0 or dark_prob < 0.0 or bright_prob < 0.0:
            raise ValueError(
                "rgb_light_aug probabilities must be non-negative: "
                f"normal={normal_prob}, dark={dark_prob}, bright={bright_prob}"
            )
        prob_sum = normal_prob + dark_prob + bright_prob
        if prob_sum <= 0.0:
            raise ValueError("rgb_light_aug probabilities sum to zero.")

        self._rgb_light_aug_enabled = True
        self._rgb_light_profile_name = profile_name
        self._rgb_light_probs = (
            normal_prob / prob_sum,
            dark_prob / prob_sum,
            bright_prob / prob_sum,
        )
        self._rgb_light_dark_gain_range = self._as_gain_range(
            profile_cfg.get("dark_gain_range", [1.0, 1.0]),
            "dark_gain_range",
        )
        self._rgb_light_bright_gain_range = self._as_gain_range(
            profile_cfg.get("bright_gain_range", [1.0, 1.0]),
            "bright_gain_range",
        )

        print(
            "[Go2NavRL] RGB light augmentation enabled: "
            f"profile={self._rgb_light_profile_name}, "
            f"probs={self._rgb_light_probs}, "
            f"dark_gain={self._rgb_light_dark_gain_range}, "
            f"bright_gain={self._rgb_light_bright_gain_range}"
        )

    def _sample_rgb_light_gain(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return

        env_ids = env_ids.to(device=self.rgb_light_gain.device, dtype=torch.long)
        if not self._rgb_light_aug_enabled:
            self.rgb_light_gain[env_ids] = 1.0
            return

        num_envs = env_ids.numel()
        normal_prob, dark_prob, _ = self._rgb_light_probs
        mode_sample = torch.rand(num_envs, device=self.rgb_light_gain.device)
        gains = torch.ones(num_envs, device=self.rgb_light_gain.device)

        dark_mask = (mode_sample >= normal_prob) & (mode_sample < normal_prob + dark_prob)
        bright_mask = mode_sample >= normal_prob + dark_prob

        if dark_mask.any():
            low, high = self._rgb_light_dark_gain_range
            gains[dark_mask] = low + (high - low) * torch.rand(
                int(dark_mask.sum().item()), device=self.rgb_light_gain.device
            )

        if bright_mask.any():
            low, high = self._rgb_light_bright_gain_range
            gains[bright_mask] = low + (high - low) * torch.rand(
                int(bright_mask.sum().item()), device=self.rgb_light_gain.device
            )

        self.rgb_light_gain[env_ids] = gains

    def _preprocess_rgb(self, rgb_data: torch.Tensor, env_ids: torch.Tensor = None) -> torch.Tensor:
        """Normalize RGB observations to [B, 3, H, W]."""
        rgb = rgb_data[..., :3]
        if not torch.is_floating_point(rgb):
            rgb = rgb.float() / 255.0
        elif rgb.amax() > 1.5:
            rgb = rgb / 255.0
        rgb = rgb.clamp(0.0, 1.0)
        if env_ids is not None:
            env_ids = env_ids.to(device=self.rgb_light_gain.device, dtype=torch.long)
            light_gain = self.rgb_light_gain[env_ids].to(device=rgb.device, dtype=rgb.dtype)
            rgb = (rgb * light_gain.view(-1, 1, 1, 1)).clamp(0.0, 1.0)
        rgb = rgb.permute(0, 3, 1, 2)
        if rgb.shape[-2:] != (self._rgb_obs_h, self._rgb_obs_w):
            rgb = torch.nn.functional.interpolate(
                rgb,
                size=(self._rgb_obs_h, self._rgb_obs_w),
                mode="bilinear",
                align_corners=False,
            )
        mean = torch.tensor([0.485, 0.456, 0.406], device=rgb.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=rgb.device).view(1, 3, 1, 1)
        return (rgb - mean) / std

    def _update_vision_obs(self):
        """Update the lower-rate RGB cache after the Event capture."""
        self.rgb_new_flag.zero_()
        self.rgb_age_s.add_(self.dt).clamp_(max=self._rgb_stale_after_s)
        self._rgb_step_counter += 1

        if not self.event_enabled:
            return

        rgb_due = (self._rgb_step_counter % self._rgb_update_interval) == 0

        if rgb_due.any():
            rgb_update_ids = torch.where(rgb_due)[0]
            rgb_data = self._require_camera_rgb_batch(
                self._rgb_camera_name,
                context="Policy RGB update",
            )
            try:
                rgb_obs = self._preprocess_rgb(rgb_data[rgb_update_ids], rgb_update_ids)
            except Exception as exc:
                raise RuntimeError(
                    "Policy RGB preprocessing failed "
                    f"(rgb_shape={tuple(rgb_data.shape)}, update_count={rgb_update_ids.numel()})."
                ) from exc

            self.rgb_obs[rgb_update_ids] = rgb_obs
            self.rgb_age_s[rgb_update_ids] = 0.0
            self.rgb_valid_flag[rgb_update_ids] = 1.0
            self.rgb_new_flag[rgb_update_ids] = 1.0

    def _set_specs(self):
        # State order: goal direction (2), distance, body velocity (2), yaw rate.
        observation_dim = 6

        self.observation_spec = CompositeSpec(
            {
                "agents": CompositeSpec(
                    {
                        "observation": CompositeSpec(
                            {
                                "state": UnboundedContinuousTensorSpec(
                                    (observation_dim,), device=self.device
                                ),
                                "direction": UnboundedContinuousTensorSpec(
                                    (1, 2), device=self.device
                                ),
                                "rgb_obs": UnboundedContinuousTensorSpec(
                                    (self._rgb_channels, self._rgb_obs_h, self._rgb_obs_w),
                                    device=self.device,
                                ),
                                "event_obs": UnboundedContinuousTensorSpec(
                                    (self._event_channels, self._event_obs_h, self._event_obs_w),
                                    device=self.device,
                                ),
                                "event_valid": UnboundedContinuousTensorSpec(
                                    (1,), device=self.device
                                ),
                                "event_new": UnboundedContinuousTensorSpec(
                                    (1,), device=self.device
                                ),
                                "event_age_norm": UnboundedContinuousTensorSpec(
                                    (1,), device=self.device
                                ),
                                "event_density": UnboundedContinuousTensorSpec(
                                    (1,), device=self.device
                                ),
                                "rgb_valid": UnboundedContinuousTensorSpec(
                                    (1,), device=self.device
                                ),
                                "rgb_new": UnboundedContinuousTensorSpec((1,), device=self.device),
                                "rgb_age_norm": UnboundedContinuousTensorSpec(
                                    (1,), device=self.device
                                ),
                            }
                        ),
                    }
                ).expand(self.num_envs)
            },
            shape=[self.num_envs],
            device=self.device,
        )

        self.action_spec = (
            CompositeSpec(
                {
                    "agents": CompositeSpec(
                        {
                            "action": BoundedTensorSpec(-1.0, 1.0, (3,), device=self.device),
                        }
                    )
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )

        self.reward_spec = (
            CompositeSpec(
                {"agents": CompositeSpec({"reward": UnboundedContinuousTensorSpec((1,))})}
            )
            .expand(self.num_envs)
            .to(self.device)
        )

        self.done_spec = (
            CompositeSpec(
                {
                    "done": DiscreteTensorSpec(2, (1,), dtype=torch.bool),
                    "terminated": DiscreteTensorSpec(2, (1,), dtype=torch.bool),
                    "truncated": DiscreteTensorSpec(2, (1,), dtype=torch.bool),
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )

        self.stats_spec = (
            CompositeSpec(
                {
                    "return": UnboundedContinuousTensorSpec(1),
                    "episode_len": UnboundedContinuousTensorSpec(1),
                    "reach_goal": UnboundedContinuousTensorSpec(1),
                    "collision": UnboundedContinuousTensorSpec(1),
                    "static_collision": UnboundedContinuousTensorSpec(1),
                    "dynamic_collision": UnboundedContinuousTensorSpec(1),
                    "out_of_bounds": UnboundedContinuousTensorSpec(1),
                    "is_fallen": UnboundedContinuousTensorSpec(1),
                    "truncated": UnboundedContinuousTensorSpec(1),
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )

        self.info_spec = (
            CompositeSpec(
                {
                    "env_ids": DiscreteTensorSpec(
                        self.num_envs,
                        (),
                        dtype=torch.long,
                        device=self.device,
                    ),
                    "target_pos": UnboundedContinuousTensorSpec((3,), device=self.device),
                    "target_yaw": UnboundedContinuousTensorSpec((), device=self.device),
                    "current_pos": UnboundedContinuousTensorSpec((2,), device=self.device),
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )

        self.observation_spec["stats"] = self.stats_spec
        self.observation_spec["info"] = self.info_spec

    @property
    def batch_size(self):
        return torch.Size([self.num_envs])

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        return self

    def reset(self, env_ids: torch.Tensor = None) -> TensorDictBase:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)

        if env_ids.numel() != self.num_envs:
            self._reset_idx(env_ids)
            return self._compute_observation()

        self.go2_obs, _ = self.go2_env.reset()

        # Only a full reset can restart the shared obstacle trajectories.
        if hasattr(self, "dyn_obs_manager"):
            self.dyn_obs_manager.reset()

        if isinstance(self.go2_obs, dict):
            if "policy" in self.go2_obs:
                self.go2_obs = self.go2_obs["policy"]
        elif isinstance(self.go2_obs, tuple):
            self.go2_obs = self.go2_obs[0]

        self.rgb_obs[env_ids] = 0.0
        self.event_obs[env_ids] = 0.0
        self.event_age_s[env_ids] = self._event_stale_after_s
        self.event_valid_flag[env_ids] = 0.0
        self.event_new_flag[env_ids] = 0.0
        self.event_density[env_ids] = 0.0
        self.rgb_age_s[env_ids] = self._rgb_stale_after_s
        self.rgb_valid_flag[env_ids] = 0.0
        self.rgb_new_flag[env_ids] = 0.0
        self._sample_rgb_light_gain(env_ids)
        self._rgb_step_counter[env_ids] = self._rgb_update_interval - 1

        from go2.go2_ctrl import set_vel_command

        zero_cmd = torch.zeros(self.num_envs, 3, device=self.device)
        set_vel_command(zero_cmd)

        self.go2_obs[:, 9:12] = zero_cmd

        self._reset_target(env_ids)

        pos = self.robot.data.root_pos_w[:, :3]
        random_yaw = torch.rand(self.num_envs, device=self.device) * 2 * torch.pi - torch.pi
        random_quat = self._yaw_to_quat(random_yaw)

        current_root_state = self.robot.data.default_root_state.clone()
        current_root_state[:, :3] = pos
        current_root_state[:, 3:7] = random_quat
        self.robot.write_root_state_to_sim(current_root_state)
        self.robot.update(dt=0.0)

        from go2.go2_ctrl import base_vel_cmd_input

        base_vel_cmd_input[env_ids] = 0.0
        self.go2_obs[env_ids, 36:48] = 0.0
        with torch.inference_mode():
            new_obs_dict = self.go2_env.unwrapped.observation_manager.compute()
            policy_obs = self._require_policy_observation(new_obs_dict, context="Full reset")
            self.go2_obs[env_ids] = policy_obs[env_ids]
        self.go2_obs[env_ids, 9:12] = 0.0

        # Initialize the event reference only after the new pose is applied.
        if self.event_enabled and hasattr(self, "event_backend"):
            self.event_backend.reset(env_ids)
            self.event_generation_ids[env_ids] = self.event_backend.generation_id[env_ids].view(
                -1, 1
            )

        self.stats[env_ids] = 0.0
        self.progress_buf[env_ids] = 0
        self.last_action[env_ids] = 0.0
        self.penalty_smooth[env_ids] = 0.0
        self.prev_dynamic_prediction_risk[env_ids] = 0.0
        self.dynamic_prediction_history_valid[env_ids] = False
        self.terminated[env_ids] = False
        self.truncated[env_ids] = False
        self.base_contact[env_ids] = False

        reset_distance = (
            self.target_pos[env_ids, :2] - self.robot.data.root_pos_w[env_ids, :2]
        ).norm(dim=-1)
        self.initial_distance[env_ids] = reset_distance

        return self._compute_observation()

    def _reset_target(self, env_ids: torch.Tensor):
        num_reset = env_ids.shape[0]

        EDGE_POS = self.spawn_edge
        robot_pos = self.robot.data.root_pos_w[env_ids, :3]

        target_pos = torch.zeros(num_reset, 3, device=self.device)

        lateral_range = min(self.target_lateral_range, EDGE_POS)
        lateral_pos = (2.0 * lateral_range) * torch.rand(
            num_reset, device=self.device
        ) - lateral_range
        edge_pos = torch.full((num_reset,), EDGE_POS, device=self.device)
        x_dominant_edge = robot_pos[:, 0].abs() > robot_pos[:, 1].abs()

        target_pos[:, 0] = torch.where(
            x_dominant_edge,
            torch.where(robot_pos[:, 0] >= 0.0, -edge_pos, edge_pos),
            lateral_pos,
        )
        target_pos[:, 1] = torch.where(
            x_dominant_edge,
            lateral_pos,
            torch.where(robot_pos[:, 1] >= 0.0, -edge_pos, edge_pos),
        )

        self.target_pos[env_ids] = target_pos

        self.target_dir[env_ids] = self.target_pos[env_ids] - robot_pos

        rpos_2d = self.target_dir[env_ids, :2]
        self.goal_yaw[env_ids] = torch.atan2(rpos_2d[:, 1], rpos_2d[:, 0])

    def step(self, tensordict: TensorDictBase) -> TensorDictBase:
        high_level_action = tensordict[("agents", "action")].clone().detach()
        startup_scale = ((self.progress_buf.float() + 1.0) / 10.0).clamp(max=1.0).unsqueeze(-1)
        executed_high_level_action = high_level_action * startup_scale
        self.penalty_smooth = (executed_high_level_action - self.last_action).square().sum(dim=-1)
        vx_body = executed_high_level_action[:, 0] * self.cfg.limits.vx_max
        self.last_action = executed_high_level_action.clone()
        vy_body = executed_high_level_action[:, 1] * self.cfg.limits.vy_max
        yaw_rate = executed_high_level_action[:, 2] * self.cfg.limits.yaw_rate_max
        raw_scaled_action = torch.stack([vx_body, vy_body, yaw_rate], dim=-1)
        action_to_execute = raw_scaled_action
        set_vel_command(action_to_execute)
        self.event_new_flag.zero_()
        self.event_age_s.add_(self.dt).clamp_(max=self._event_stale_after_s)

        if self.cfg.env_dyn.num_obstacles > 0:
            self._move_dynamic_obstacles()

        for _ in range(self.control_substeps):
            self.go2_obs[:, 9:12] = action_to_execute.clone()

            with torch.inference_mode():
                low_level_action = self.low_level_policy(self.go2_obs)

            self.go2_obs, _, _, _ = self.go2_env.step(low_level_action)

        self._update_event_frame()

        self._update_vision_obs()

        obs_td = self._compute_observation()
        self._compute_reward()

        self.progress_buf += 1
        self._check_termination()
        self.stats["return"] += self.reward
        self.stats["episode_len"][:] = self.progress_buf.unsqueeze(1)
        self.stats["truncated"] = self.truncated.float()
        done_snapshot = (self.terminated | self.truncated).clone()
        terminated_snapshot = self.terminated.clone()
        truncated_snapshot = self.truncated.clone()
        stats_snapshot = self.stats.clone()

        transition_next = obs_td
        rollout_next = transition_next

        done_ids = torch.where(done_snapshot.squeeze(-1))[0]
        if done_ids.numel() > 0:
            self._reset_idx(done_ids)
            # Bootstrap from the terminal observation and resume collection from the reset pose.
            rollout_next = self._compute_observation()

        return TensorDict(
            {
                "agents": TensorDict(
                    {
                        "observation": rollout_next[("agents", "observation")],
                        "reward": self.reward.clone(),
                    },
                    [self.num_envs],
                ),
                "done": done_snapshot,
                "terminated": terminated_snapshot,
                "truncated": truncated_snapshot,
                "stats": stats_snapshot,
                "next": transition_next,
                "rollout_next": rollout_next,
            },
            self.batch_size,
        )

    def _reset_idx(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return

        self.go2_env.unwrapped._reset_idx(env_ids)

        self.robot.update(dt=0.0)

        if hasattr(self.scene, "sensors"):
            height_scanner = self.scene.sensors.get("height_scanner")
            if height_scanner is not None:
                height_scanner.update(dt=0.0)

        action_manager = self.go2_env.unwrapped.action_manager
        if hasattr(action_manager, "reset"):
            action_manager.reset(env_ids)
        if hasattr(action_manager, "_action"):
            action_manager._action[env_ids] = 0.0

        self.terminated[env_ids] = False
        self.truncated[env_ids] = False
        self.stats[env_ids] = 0.0
        self.progress_buf[env_ids] = 0
        self.last_action[env_ids] = 0.0
        self.penalty_smooth[env_ids] = 0.0
        self.prev_dynamic_prediction_risk[env_ids] = 0.0
        self.dynamic_prediction_history_valid[env_ids] = False
        self.base_contact[env_ids] = False

        self.rgb_obs[env_ids] = 0.0
        self.event_obs[env_ids] = 0.0
        self.event_age_s[env_ids] = self._event_stale_after_s
        self.event_valid_flag[env_ids] = 0.0
        self.event_new_flag[env_ids] = 0.0
        self.event_density[env_ids] = 0.0
        self.rgb_age_s[env_ids] = self._rgb_stale_after_s
        self.rgb_valid_flag[env_ids] = 0.0
        self.rgb_new_flag[env_ids] = 0.0
        self._sample_rgb_light_gain(env_ids)
        self._rgb_step_counter[env_ids] = self._rgb_update_interval - 1

        self._reset_target(env_ids)

        pos = self.robot.data.root_pos_w[env_ids]
        self.target_dir[env_ids] = self.target_pos[env_ids] - pos[:, :3]

        num_reset = env_ids.shape[0]
        random_yaw = torch.rand(num_reset, device=self.device) * 2 * torch.pi - torch.pi
        random_quat = self._yaw_to_quat(random_yaw)

        current_root_state = self.robot.data.default_root_state[env_ids].clone()
        current_root_state[:, :3] = pos[:, :3]
        current_root_state[:, 3:7] = random_quat
        current_root_state[:, 7:10] = 0.0
        current_root_state[:, 10:13] = 0.0
        self.robot.write_root_state_to_sim(current_root_state, env_ids)
        self.robot.update(dt=0.0)

        from go2.go2_ctrl import base_vel_cmd_input

        base_vel_cmd_input[env_ids] = 0.0

        self.go2_obs[env_ids, 36:48] = 0.0

        with torch.inference_mode():
            new_obs_dict = self.go2_env.unwrapped.observation_manager.compute()
            policy_obs = self._require_policy_observation(new_obs_dict, context="Partial reset")
            self.go2_obs[env_ids] = policy_obs[env_ids]

        self.go2_obs[env_ids, 9:12] = 0.0

        if self.event_enabled and hasattr(self, "event_backend"):
            self.event_backend.reset(env_ids)
            self.event_generation_ids[env_ids] = self.event_backend.generation_id[env_ids].view(
                -1, 1
            )

        reset_distance = (self.target_pos[env_ids, :2] - pos[:, :2]).norm(dim=-1)
        self.initial_distance[env_ids] = reset_distance

    def _yaw_to_quat(self, yaw: torch.Tensor) -> torch.Tensor:
        half_yaw = yaw * 0.5
        w = torch.cos(half_yaw)
        x = torch.zeros_like(yaw)
        y = torch.zeros_like(yaw)
        z = torch.sin(half_yaw)
        return torch.stack([w, x, y, z], dim=-1)

    def _compute_observation(self) -> TensorDictBase:
        robot_pos_2d = self.robot.data.root_pos_w[:, :2]
        robot_quat = self.robot.data.root_quat_w
        robot_vel_2d = self.robot.data.root_lin_vel_w[:, :2]
        robot_yaw_rate = self.robot.data.root_ang_vel_b[:, 2]

        current_yaw = self._quat_to_yaw(robot_quat)

        target_pos_2d = self.target_pos[:, :2]
        rpos_2d = target_pos_2d - robot_pos_2d

        distance = rpos_2d.norm(dim=-1, keepdim=True)
        goal_yaw = torch.atan2(rpos_2d[:, 1], rpos_2d[:, 0])

        rpos_body_2d = self._world_to_body_2d(rpos_2d, current_yaw)
        vel_body_2d = self._world_to_body_2d(robot_vel_2d, current_yaw)

        rpos_body_dir = rpos_body_2d / distance.clamp(min=1e-6)
        target_dir_body = rpos_body_dir

        state = torch.cat(
            [
                rpos_body_dir,
                distance,
                vel_body_2d,
                robot_yaw_rate.unsqueeze(-1),
            ],
            dim=-1,
        )

        target_dir_2d = target_dir_body

        event_age_norm = (self.event_age_s / self._event_stale_after_s).clamp(0.0, 1.0)
        rgb_age_norm = (self.rgb_age_s / self._rgb_stale_after_s).clamp(0.0, 1.0)

        obs = TensorDict(
            {
                "agents": TensorDict(
                    {
                        "observation": TensorDict(
                            {
                                "state": state,
                                "direction": target_dir_2d.unsqueeze(1),
                                "rgb_obs": self.rgb_obs.clone(),
                                "event_obs": self.event_obs.clone(),
                                "event_valid": self.event_valid_flag.clone(),
                                "event_new": self.event_new_flag.clone(),
                                "event_age_norm": event_age_norm,
                                "event_density": self.event_density.clone(),
                                "rgb_valid": self.rgb_valid_flag.clone(),
                                "rgb_new": self.rgb_new_flag.clone(),
                                "rgb_age_norm": rgb_age_norm,
                            },
                            [self.num_envs],
                        ),
                    },
                    [self.num_envs],
                ),
                "stats": self.stats.clone(),
                "info": TensorDict(
                    {
                        "env_ids": torch.arange(self.num_envs, device=self.device),
                        "target_pos": self.target_pos,
                        "target_yaw": goal_yaw,
                        "current_pos": robot_pos_2d,
                    },
                    [self.num_envs],
                ),
            },
            [self.num_envs],
        )

        return obs

    def _get_static_footprint_geometry(
        self,
        robot_pos_xy: torch.Tensor,
        robot_yaw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return OBB-to-static-obstacle clearance and nearest direction."""
        return obb_aabb_signed_clearance(
            robot_centers=robot_pos_xy,
            robot_yaw=robot_yaw,
            robot_half_length=self.robot_footprint_half_length,
            robot_half_width=self.robot_footprint_half_width,
            obstacle_bounds=self.static_obs_bounds_tensor,
        )

    def _get_static_footprint_clearance(
        self,
        robot_pos_xy: torch.Tensor,
        robot_yaw: torch.Tensor,
    ) -> torch.Tensor:
        if self.static_obs_num == 0:
            return torch.full(
                (robot_pos_xy.shape[0],),
                self.obstacle_distance_cap,
                device=robot_pos_xy.device,
            )
        clearance_all, _ = self._get_static_footprint_geometry(
            robot_pos_xy,
            robot_yaw,
        )
        return clearance_all.min(dim=1).values.clamp(max=self.obstacle_distance_cap)

    def _get_static_separation_terms(
        self,
        clearance_all: torch.Tensor,
        obstacle_direction: torch.Tensor,
        robot_vel_xy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return outer warning risk and inner clearance penalty."""
        if self.static_obs_num == 0:
            zeros = torch.zeros(robot_vel_xy.shape[0], device=self.device)
            return zeros, zeros
        closing_speed = (robot_vel_xy.unsqueeze(1) * obstacle_direction).sum(dim=-1).clamp(min=0.0)
        closing_ratio = (closing_speed / float(self.cfg.limits.vx_max)).clamp(max=1.0)

        warning_ratio = (
            (self.static_separation_warning_range - clearance_all)
            / (self.static_separation_warning_range - self.static_separation_hard_margin)
        ).clamp(min=0.0, max=1.0)
        warning_risk = self.static_separation_warning_max * closing_ratio * warning_ratio.square()

        hard_ratio = (
            (self.static_separation_hard_margin - clearance_all)
            / self.static_separation_hard_margin
        ).clamp(min=0.0, max=1.0)
        hard_risk = self.static_separation_hard_max * hard_ratio.square()

        non_collision = (clearance_all >= 0.0).float()
        max_warning_risk = (warning_risk * non_collision).max(dim=1).values
        hard_penalty = -(hard_risk * non_collision).max(dim=1).values
        return max_warning_risk, hard_penalty

    def _update_dynamic_obstacle_metrics(
        self,
        robot_pos: torch.Tensor,
        robot_yaw: torch.Tensor,
    ) -> None:
        """Update dynamic-obstacle collision metrics used by rewards only."""
        if self.cfg.env_dyn.num_obstacles == 0 or not hasattr(self, "dyn_obs_manager"):
            self.dyn_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.dyn_obs_clearance_all = torch.full(
                (self.num_envs, 1), self.obstacle_distance_cap, device=self.device
            )
            return

        dyn_collision, dyn_obs_clearance_all = compute_dynamic_obstacle_metrics(
            robot_pos=robot_pos,
            dyn_obs_pos=self.dyn_obs_pos,
            dyn_obs_size=self.dyn_obs_size,
            dyn_obs_shape_type=self.dyn_obs_shape_type,
            obstacle_distance_cap=self.obstacle_distance_cap,
            device=self.device,
            robot_yaw=robot_yaw,
            robot_half_length=self.robot_footprint_half_length,
            robot_half_width=self.robot_footprint_half_width,
        )

        self.dyn_collision = dyn_collision
        self.dyn_obs_clearance_all = dyn_obs_clearance_all

    def _compute_reward(self):
        robot_vel_body = self.robot.data.root_lin_vel_b[:, :2]

        robot_pos = self.robot.data.root_pos_w[:, :3]
        robot_yaw = self._quat_to_yaw(self.robot.data.root_quat_w)
        rpos = self.target_pos - robot_pos
        current_distance = rpos[:, :2].norm(dim=-1, keepdim=True)
        goal_dir_w = rpos[:, :2] / current_distance.clamp(min=1e-6)
        current_goal_distance = current_distance.squeeze(-1)
        goal_yaw = torch.atan2(
            goal_dir_w[:, 1],
            goal_dir_w[:, 0],
        )
        heading_error = self._normalize_angle(goal_yaw - robot_yaw)

        robot_vel_w = self.robot.data.root_lin_vel_w[:, :2]
        vx_max = float(self.cfg.limits.vx_max)
        if vx_max <= 0.0:
            raise ValueError("limits.vx_max must be positive for goal rewards.")

        initial_distance = self.initial_distance.clamp(min=1.0)
        global_approach_scale = (0.6 * initial_distance).clamp(min=1.5)
        approach_global = 1.0 / (1.0 + (current_goal_distance / global_approach_scale).square())
        approach_near = 1.0 / (1.0 + (current_goal_distance / 1.5).square())
        reward_approach = 0.75 * approach_global + 0.25 * approach_near

        goal_velocity = (robot_vel_w * goal_dir_w).sum(dim=-1)
        reward_goal_velocity = (goal_velocity / vx_max).clamp(-1.0, 1.0)
        reward_heading = heading_alignment_value(heading_error)

        penalty_smooth = self.penalty_smooth

        dist_1d = current_distance.squeeze(-1)
        reward_reach_goal = (dist_1d < 0.5).float()

        self._current_static_clearance_dist = None
        if self.static_obs_num > 0:
            static_clearance_all, static_obstacle_direction = self._get_static_footprint_geometry(
                robot_pos[:, :2], robot_yaw
            )
            static_clearance_dist = static_clearance_all.min(dim=1).values.clamp(
                max=self.obstacle_distance_cap
            )
            self._current_static_clearance_dist = static_clearance_dist
            (
                current_static_warning_risk,
                penalty_static_separation,
            ) = self._get_static_separation_terms(
                static_clearance_all,
                static_obstacle_direction,
                robot_vel_w,
            )

            static_collision_mask = static_clearance_dist < 0.0
            penalty_static_separation = penalty_static_separation * (~static_collision_mask).float()
            penalty_collision_static = static_collision_mask.float().neg()

        else:
            current_static_warning_risk = torch.zeros(
                self.num_envs,
                device=self.device,
            )
            penalty_static_separation = torch.zeros(
                self.num_envs,
                device=self.device,
            )
            static_clearance_dist = torch.full(
                (self.num_envs,),
                float("inf"),
                device=self.device,
            )
            static_collision_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            penalty_collision_static = torch.zeros(self.num_envs, device=self.device)

        self._update_dynamic_obstacle_metrics(robot_pos, robot_yaw)

        if self.cfg.env_dyn.num_obstacles > 0 and hasattr(self, "dyn_obs_clearance_all"):
            min_dynamic_clearance = self.dyn_obs_clearance_all.min(dim=1).values

            dynamic_separation_ratio = (
                (self.dynamic_separation_margin - min_dynamic_clearance)
                / self.dynamic_separation_margin
            ).clamp(min=0.0, max=1.0)
            dynamic_warning_ratio = (
                (self.dynamic_separation_warning_range - min_dynamic_clearance)
                / (self.dynamic_separation_warning_range - self.dynamic_separation_margin)
            ).clamp(min=0.0, max=1.0)
            penalty_dynamic_separation = -(
                (
                    dynamic_separation_ratio
                    + self.dynamic_separation_warning_max * dynamic_warning_ratio.square()
                )
                * (min_dynamic_clearance >= 0.0).float()
            )

            dynamic_collision_mask = min_dynamic_clearance < 0.0
            penalty_collision_dynamic = dynamic_collision_mask.float().neg()

            (
                current_dynamic_prediction_risk,
                predicted_min_dynamic_clearance,
            ) = compute_dynamic_obstacle_predictive_risk(
                robot_pos=robot_pos,
                robot_vel=robot_vel_w,
                robot_yaw=robot_yaw,
                robot_yaw_rate=self.robot.data.root_ang_vel_w[:, 2],
                dyn_obs_pos=self.dyn_obs_pos,
                dyn_obs_vel=self.dyn_obs_vel,
                dyn_obs_size=self.dyn_obs_size,
                dyn_obs_shape_type=self.dyn_obs_shape_type,
                prediction_times=self.dynamic_prediction_times,
                safe_clearance=self.dynamic_prediction_safe_clearance,
                obstacle_distance_cap=self.obstacle_distance_cap,
                robot_half_length=self.robot_footprint_half_length,
                robot_half_width=self.robot_footprint_half_width,
            )
            # Goal gating uses unweighted far risk even when the safety reward discounts it.
            far_dynamic_prediction_risk, _ = compute_dynamic_obstacle_predictive_risk(
                robot_pos=robot_pos,
                robot_vel=robot_vel_w,
                robot_yaw=robot_yaw,
                robot_yaw_rate=self.robot.data.root_ang_vel_w[:, 2],
                dyn_obs_pos=self.dyn_obs_pos,
                dyn_obs_vel=self.dyn_obs_vel,
                dyn_obs_size=self.dyn_obs_size,
                dyn_obs_shape_type=self.dyn_obs_shape_type,
                prediction_times=self.dynamic_prediction_far_times,
                safe_clearance=self.dynamic_prediction_safe_clearance,
                obstacle_distance_cap=self.obstacle_distance_cap,
                robot_half_length=self.robot_footprint_half_length,
                robot_half_width=self.robot_footprint_half_width,
            )
            gate_dynamic_danger = unweighted_dynamic_prediction_danger(
                current_dynamic_prediction_risk,
                far_dynamic_prediction_risk,
            )
            safety_prediction_risk = torch.maximum(
                current_dynamic_prediction_risk,
                self.dynamic_prediction_far_weight * far_dynamic_prediction_risk,
            )
            dynamic_risk_change = torch.where(
                self.dynamic_prediction_history_valid,
                self.prev_dynamic_prediction_risk - safety_prediction_risk,
                torch.zeros_like(current_dynamic_prediction_risk),
            )
            dynamic_hold_danger = (
                (self.dynamic_prediction_safe_clearance - predicted_min_dynamic_clearance)
                / self.dynamic_prediction_safe_clearance
            ).clamp(min=0.0)
            dynamic_hold_danger = torch.maximum(
                dynamic_hold_danger,
                self.dynamic_prediction_far_weight * far_dynamic_prediction_risk.sqrt(),
            )
            reward_dynamic_safety = (
                self.dynamic_prediction_risk_change_scale * dynamic_risk_change
                - self.dynamic_prediction_risk_hold_scale * dynamic_hold_danger
            ) * (~dynamic_collision_mask).float()

        else:
            penalty_dynamic_separation = torch.zeros(
                self.num_envs,
                device=self.device,
            )
            min_dynamic_clearance = torch.full(
                (self.num_envs,),
                float("inf"),
                device=self.device,
            )
            dynamic_collision_mask = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            penalty_collision_dynamic = torch.zeros(self.num_envs, device=self.device)
            current_dynamic_prediction_risk = torch.zeros(
                self.num_envs,
                device=self.device,
            )
            far_dynamic_prediction_risk = torch.zeros_like(current_dynamic_prediction_risk)
            safety_prediction_risk = current_dynamic_prediction_risk
            gate_dynamic_danger = torch.zeros(
                self.num_envs,
                device=self.device,
            )
            predicted_min_dynamic_clearance = torch.full(
                (self.num_envs,),
                self.obstacle_distance_cap,
                device=self.device,
            )
            reward_dynamic_safety = torch.zeros(
                self.num_envs,
                device=self.device,
            )

        nearest_obstacle_clearance = torch.minimum(
            static_clearance_dist,
            min_dynamic_clearance,
        )
        planar_speed_w = robot_vel_w.norm(dim=-1)
        safe_idle = (
            (planar_speed_w < 0.2) & (nearest_obstacle_clearance > 0.3) & (self.progress_buf > 5)
        )

        out_of_bounds_mask = (robot_pos[:, 0].abs() > self.map_range[0]) | (
            robot_pos[:, 1].abs() > self.map_range[1]
        )
        penalty_out_of_bounds = out_of_bounds_mask.float().neg()

        fall_state = self._get_fall_state()

        pure_fall_mask = (
            fall_state["is_fallen_now"] & (~static_collision_mask) & (~dynamic_collision_mask)
        )
        penalty_fall_pure = -pure_fall_mask.float()

        penalty_time = -1.0
        # Penalize transverse bypasses while leaving the start and goal edges accessible.
        penalty_outer_corridor = task_aligned_outer_corridor_penalty(
            robot_pos[:, :2],
            self.target_pos[:, :2],
            soft_start=self.obstacle_range - 1.5,
            soft_full=self.obstacle_range,
        )
        static_goal_shaping_scale = obstacle_danger_goal_shaping_scale(
            current_static_warning_risk,
            torch.zeros_like(gate_dynamic_danger),
            static_warning_max=self.static_separation_warning_max,
            minimum_scale=0.30,
        )
        goal_shaping_scale = torch.minimum(
            static_goal_shaping_scale,
            1.0 - gate_dynamic_danger,
        )

        weighted_components = {
            "reward_approach": (reward_approach * self.reward_weights["reward_approach"]),
            "reward_goal_velocity": (
                reward_goal_velocity
                * goal_shaping_scale
                * self.reward_weights["reward_goal_velocity"]
            ),
            "reward_heading": (
                reward_heading * goal_shaping_scale * self.reward_weights["reward_heading"]
            ),
            "penalty_out_of_bounds": (
                penalty_out_of_bounds * self.reward_weights["penalty_out_of_bounds"]
            ),
            "reward_reach_goal": reward_reach_goal * self.reward_weights["reward_reach_goal"],
            "penalty_static_separation": (
                penalty_static_separation * self.reward_weights["penalty_static_separation"]
            ),
            "penalty_dynamic_separation": (
                penalty_dynamic_separation * self.reward_weights["penalty_dynamic_separation"]
            ),
            "reward_dynamic_safety": (
                reward_dynamic_safety * self.reward_weights["reward_dynamic_safety"]
            ),
            "penalty_collision_static": (
                penalty_collision_static * self.reward_weights["penalty_collision_static"]
            ),
            "penalty_collision_dynamic": (
                penalty_collision_dynamic * self.reward_weights["penalty_collision_dynamic"]
            ),
            "penalty_outer_corridor": (
                penalty_outer_corridor * self.reward_weights["penalty_outer_corridor"]
            ),
            "penalty_fall_pure": (penalty_fall_pure * self.reward_weights["penalty_fall_pure"]),
            "penalty_time": torch.full_like(
                reward_approach,
                penalty_time * self.reward_weights["penalty_time"],
            ),
            "penalty_smooth": (-penalty_smooth * self.reward_weights["penalty_smooth"]),
        }
        self.reward = sum(weighted_components.values()).unsqueeze(-1)

        if self.log_reward_components:
            self.reward_components = {
                name: value.detach() for name, value in weighted_components.items()
            }
            self.reward_components["reward_total"] = self.reward.squeeze(-1).detach()
            heading_error_deg = heading_error * (180.0 / math.pi)
            self.reward_components.update(
                {
                    "motion/heading_error_signed_deg": heading_error_deg.detach(),
                    "motion/heading_error_abs_deg": heading_error_deg.abs().detach(),
                    "motion/body_vx_signed_mps": robot_vel_body[:, 0].detach(),
                    "motion/body_vx_abs_mps": robot_vel_body[:, 0].abs().detach(),
                    "motion/body_vy_signed_mps": robot_vel_body[:, 1].detach(),
                    "motion/body_vy_abs_mps": robot_vel_body[:, 1].abs().detach(),
                    "motion/goal_velocity_signed_mps": goal_velocity.detach(),
                    "motion/goal_in_front_fraction": (torch.cos(heading_error) > 0.0)
                    .float()
                    .detach(),
                    "motion/freeze_fraction": safe_idle.float().detach(),
                    "motion/goal_shaping_scale": goal_shaping_scale.detach(),
                    "goal/distance_m": current_goal_distance.detach(),
                    "goal/approach_value": reward_approach.detach(),
                    "dynamic/prediction_risk": (current_dynamic_prediction_risk.detach()),
                    "dynamic/far_prediction_risk": (far_dynamic_prediction_risk.detach()),
                    "dynamic/safety_prediction_risk": (safety_prediction_risk.detach()),
                    "dynamic/far_only_risk_fraction": (
                        (current_dynamic_prediction_risk == 0.0) & (safety_prediction_risk > 0.0)
                    )
                    .float()
                    .detach(),
                    "dynamic/prediction_danger": (
                        current_dynamic_prediction_risk.clamp(min=0.0).sqrt().detach()
                    ),
                    "dynamic/risk_active_fraction": (current_dynamic_prediction_risk > 0.0)
                    .float()
                    .detach(),
                    "dynamic/current_clearance_m": (
                        min_dynamic_clearance.clamp(max=self.obstacle_distance_cap).detach()
                    ),
                    "dynamic/predicted_clearance_m": (predicted_min_dynamic_clearance.detach()),
                    "dynamic/positive_goal_velocity_reward_under_risk": (
                        reward_goal_velocity.clamp(min=0.0)
                        * goal_shaping_scale
                        * self.reward_weights["reward_goal_velocity"]
                        * (current_dynamic_prediction_risk > 0.0).float()
                    ).detach(),
                }
            )
        else:
            self.reward_components = {}

        self.prev_dynamic_prediction_risk.copy_(safety_prediction_risk)
        if self.cfg.env_dyn.num_obstacles > 0:
            self.dynamic_prediction_history_valid.fill_(True)

    def _check_termination(self):
        robot_pos = self.robot.data.root_pos_w[:, :3]
        rpos = self.target_pos - robot_pos
        distance_2d = rpos[:, :2].norm(dim=-1)
        self.common_step_counter += 1

        reach_goal = distance_2d < 0.5

        if self.static_obs_num > 0:
            static_clearance_dist = self._current_static_clearance_dist
            if static_clearance_dist is None:
                robot_yaw = self._quat_to_yaw(self.robot.data.root_quat_w)
                static_clearance_dist = self._get_static_footprint_clearance(
                    robot_pos[:, :2],
                    robot_yaw,
                )
            static_collision_mask = static_clearance_dist < 0.0
        else:
            static_clearance_dist = torch.full(
                (self.num_envs,),
                float("inf"),
                device=self.device,
            )
            static_collision_mask = torch.zeros(
                self.num_envs,
                dtype=torch.bool,
                device=self.device,
            )
        self._current_static_clearance_dist = None
        self.static_clearance = static_clearance_dist.clone()
        self.static_collision = static_collision_mask
        self.dynamic_collision = torch.zeros_like(static_collision_mask)
        collision = static_collision_mask

        if hasattr(self, "dyn_collision") and self.cfg.env_dyn.num_obstacles > 0:
            self.dynamic_collision = self.dyn_collision.reshape(-1).to(dtype=torch.bool)
            collision = collision | self.dynamic_collision

        out_of_bounds = (robot_pos[:, 0].abs() > self.map_range[0]) | (
            robot_pos[:, 1].abs() > self.map_range[1]
        )

        fall_state = self._get_fall_state()
        self.base_contact = fall_state["base_contact"]
        pure_fall = fall_state["is_fallen_now"] & (~collision)

        self.terminated = (reach_goal | collision | out_of_bounds | pure_fall).unsqueeze(-1)
        self.truncated = (self.progress_buf >= self.max_episode_length).unsqueeze(-1)

        self.stats["reach_goal"] = reach_goal.float().unsqueeze(-1)
        self.stats["collision"] = collision.float().unsqueeze(-1)
        self.stats["static_collision"] = self.static_collision.float().unsqueeze(-1)
        self.stats["dynamic_collision"] = self.dynamic_collision.float().unsqueeze(-1)
        self.stats["out_of_bounds"] = out_of_bounds.float().unsqueeze(-1)
        self.stats["is_fallen"] = pure_fall.float().unsqueeze(-1)

        self.stats["truncated"] = self.truncated.float()

    def _move_dynamic_obstacles(self):
        if self.cfg.env_dyn.num_obstacles == 0 or not hasattr(self, "dyn_obs_manager"):
            return

        self.dyn_obs_manager.move_obstacles()

        if self.dyn_obs_manager.dyn_obs_state is not None:
            self.dyn_obs_state = self.dyn_obs_manager.dyn_obs_state
            self.dyn_obs_vel = self.dyn_obs_manager.dyn_obs_vel
            self.dyn_obs_size = self.dyn_obs_manager.dyn_obs_size
            self.dyn_obs_shape_type = self.dyn_obs_manager.dyn_obs_shape_type
            self.dyn_obs_origin = self.dyn_obs_manager.dyn_obs_origin
            self.dyn_obs_goal = self.dyn_obs_manager.dyn_obs_goal

    def _quat_to_yaw(self, quat: torch.Tensor) -> torch.Tensor:
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return yaw

    def _quat_to_base_up_z(self, quat: torch.Tensor) -> torch.Tensor:
        _, x, y, _ = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        return 1.0 - 2.0 * (x * x + y * y)

    def _normalize_angle(self, angle: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def _world_to_body_2d(self, vec_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        c = torch.cos(yaw)
        s = torch.sin(yaw)
        x_b = vec_w[:, 0] * c + vec_w[:, 1] * s
        y_b = -vec_w[:, 0] * s + vec_w[:, 1] * c

        return torch.stack([x_b, y_b], dim=-1)

    def set_seed(self, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)

    def close(self):
        if hasattr(self, "event_backend") and self.event_backend is not None:
            self.event_backend.close()
        self.go2_env.close()
