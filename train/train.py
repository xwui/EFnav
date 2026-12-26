import os
import sys
import argparse
import datetime
import json
import math


def _parse_gpu_ids(value: str | None, option_name: str) -> list[int] | None:
    if value is None:
        return None
    try:
        gpu_ids = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise ValueError(f"{option_name} must be a comma-separated list of integers") from exc
    if not gpu_ids or any(gpu_id < 0 for gpu_id in gpu_ids):
        raise ValueError(f"{option_name} must contain non-negative GPU IDs")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"{option_name} must not contain duplicate GPU IDs")
    return gpu_ids


def _ensure_open_file_limit(minimum: int = 65535) -> tuple[int, int] | None:
    """Raise the soft descriptor limit before Kit creates Vulkan resources."""
    if os.name != "posix":
        return None

    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < minimum:
        raise RuntimeError(
            f"RLIMIT_NOFILE hard limit is {hard}, but multi-GPU Kit startup "
            f"requires at least {minimum}."
        )
    if soft < minimum:
        resource.setrlimit(resource.RLIMIT_NOFILE, (minimum, hard))
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < minimum:
        raise RuntimeError(f"Failed to raise RLIMIT_NOFILE soft limit to {minimum}; got {soft}.")
    return int(soft), int(hard)


# Resolve device mapping before CUDA initialization.
_prelaunch_parser = argparse.ArgumentParser(add_help=False)
_prelaunch_parser.add_argument("--gpu-ids", type=str, default=None)
_prelaunch_parser.add_argument("--vulkan-gpu-ids", type=str, default=None)
_prelaunch_args, _ = _prelaunch_parser.parse_known_args()
torchrun_world_size = int(os.environ.get("WORLD_SIZE", "1"))
torchrun_local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(torchrun_world_size)))
torchrun_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
if torchrun_world_size <= 0 or torchrun_local_world_size <= 0:
    raise RuntimeError(
        "WORLD_SIZE and LOCAL_WORLD_SIZE must both be positive; got "
        f"{torchrun_world_size} and {torchrun_local_world_size}."
    )
if torchrun_local_rank < 0 or torchrun_local_rank >= torchrun_local_world_size:
    raise RuntimeError(
        f"LOCAL_RANK={torchrun_local_rank} is outside [0,{torchrun_local_world_size})."
    )
if _prelaunch_args.gpu_ids is not None:
    raise RuntimeError(
        "--gpu-ids is no longer supported because it ambiguously mixed host, "
        "CUDA-logical, and Vulkan numbering. Configure CUDA_VISIBLE_DEVICES "
        "before launch and use --vulkan-gpu-ids for Kit Device-IDs."
    )
vulkan_gpu_ids = _parse_gpu_ids(
    _prelaunch_args.vulkan_gpu_ids,
    "--vulkan-gpu-ids",
)
if vulkan_gpu_ids is not None and len(vulkan_gpu_ids) != torchrun_local_world_size:
    raise RuntimeError(
        f"--vulkan-gpu-ids contains {len(vulkan_gpu_ids)} devices, but "
        f"LOCAL_WORLD_SIZE={torchrun_local_world_size}."
    )
inherited_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
inherited_cuda_tokens = None
if inherited_cuda_visible is not None:
    inherited_cuda_tokens = [token.strip() for token in inherited_cuda_visible.split(",")]
    if not inherited_cuda_tokens or any(not token for token in inherited_cuda_tokens):
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must be a comma-separated list without "
            f"empty entries, got {inherited_cuda_visible!r}."
        )
    if len(set(inherited_cuda_tokens)) != len(inherited_cuda_tokens):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must not contain duplicate GPU entries.")
    if len(inherited_cuda_tokens) != torchrun_local_world_size:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must expose exactly one device per local "
            f"worker: found {len(inherited_cuda_tokens)} entries but "
            f"LOCAL_WORLD_SIZE={torchrun_local_world_size}. Current value: "
            f"{inherited_cuda_visible!r}."
        )
    inherited_cuda_order = os.environ.get("CUDA_DEVICE_ORDER")
    if (
        any(token.isdecimal() for token in inherited_cuda_tokens)
        and inherited_cuda_order != "PCI_BUS_ID"
    ):
        raise RuntimeError(
            "Numeric CUDA_VISIBLE_DEVICES entries are ambiguous unless "
            "CUDA_DEVICE_ORDER=PCI_BUS_ID was already set before launch. "
            "Prefer GPU UUID entries. Current values: "
            f"CUDA_VISIBLE_DEVICES={inherited_cuda_visible!r}, "
            f"CUDA_DEVICE_ORDER={inherited_cuda_order!r}."
        )
if torchrun_local_world_size > 1 and inherited_cuda_tokens is None:
    raise RuntimeError(
        "Multi-GPU training requires an explicit CUDA_VISIBLE_DEVICES list "
        "with one entry per local worker. GPU UUID entries are recommended."
    )
if inherited_cuda_tokens is not None and vulkan_gpu_ids is None:
    raise RuntimeError(
        "CUDA_VISIBLE_DEVICES is set, so --vulkan-gpu-ids is required. "
        "Vulkan Device-IDs must come from Kit's [gpu.foundation] table."
    )

process_cuda_device_id = torchrun_local_rank
process_vulkan_gpu_id = (
    vulkan_gpu_ids[torchrun_local_rank] if vulkan_gpu_ids is not None else torchrun_local_rank
)
split_gpu_binding = vulkan_gpu_ids is not None
nofile_limits = _ensure_open_file_limit()

import torch
import wandb
import hydra
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import AppLauncher


class _SplitGpuAppLauncher(AppLauncher):
    """Bind CUDA/PhysX and Vulkan when their device ordinals differ."""

    def __init__(
        self,
        launcher_args,
        *,
        cuda_device_id: int,
        vulkan_gpu_id: int,
    ):
        self._navgo2_cuda_device_id = int(cuda_device_id)
        self._navgo2_vulkan_gpu_id = int(vulkan_gpu_id)
        super().__init__(launcher_args)

    def _resolve_device_settings(self, launcher_args):
        super()._resolve_device_settings(launcher_args)
        launcher_args["physics_gpu"] = self._navgo2_cuda_device_id
        launcher_args["active_gpu"] = self._navgo2_vulkan_gpu_id
        launcher_args["multi_gpu"] = False
        print(
            "[EFnav] Pre-SimulationApp split GPU binding: "
            f"CUDA/PhysX logical {self._navgo2_cuda_device_id}, "
            f"Vulkan foundation {self._navgo2_vulkan_gpu_id}, "
            "multi_gpu=False",
            flush=True,
        )


parser = argparse.ArgumentParser(description="EFnav Training")
parser.add_argument(
    "--distributed",
    action="store_true",
    help="Bind each torchrun rank to its configured simulation/rendering GPU.",
)
parser.add_argument(
    "--gpu-ids",
    type=str,
    default=None,
    help=(
        "Deprecated and rejected: configure CUDA_VISIBLE_DEVICES before "
        "launch and use --vulkan-gpu-ids for renderer mapping."
    ),
)
parser.add_argument(
    "--vulkan-gpu-ids",
    type=str,
    default=None,
    help=(
        "Comma-separated Device-IDs from Kit's [gpu.foundation] table, one per local torchrun rank."
    ),
)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--num_envs", type=int, default=None, help="Override number of environments")
parser.add_argument(
    "--gpu-binding-check",
    action="store_true",
    help=(
        "Start Kit with the requested CUDA/PhysX/Vulkan config, then exit "
        "before creating the environment."
    ),
)

args_cli, hydra_args = parser.parse_known_args()


def _explicit_app_device(argv):
    """Return an explicit AppLauncher ``--device`` value, if present."""
    for index, argument in enumerate(argv):
        if argument == "--device":
            if index + 1 >= len(argv):
                raise ValueError("--device requires a value")
            return str(argv[index + 1])
        if argument.startswith("--device="):
            return str(argument.split("=", 1)[1])
    return None


def _parse_bool(value: object, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _extract_prelaunch_settings(overrides, cfg_dir):
    """Resolve AppLauncher device/headless settings before Isaac starts."""
    requested_device = None
    requested_headless = None
    config_name = "train"
    for index, arg in enumerate(overrides):
        clean = arg.lstrip("+")
        if clean == "--config-name":
            if index + 1 >= len(overrides):
                raise ValueError("--config-name requires a value")
            config_name = str(overrides[index + 1])
        elif clean.startswith("--config-name=") or clean.startswith("config_name="):
            config_name = clean.split("=", 1)[1]
    if not config_name:
        raise ValueError("Hydra config name must not be empty")

    yaml_path = os.path.join(cfg_dir, f"{config_name}.yaml")
    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(f"Training config does not exist: {yaml_path}")
    raw_cfg = OmegaConf.load(yaml_path)
    if raw_cfg.get("device", None) is not None:
        requested_device = str(raw_cfg.device)
    if raw_cfg.get("gpu", None) is not None:
        requested_device = f"cuda:{int(raw_cfg.gpu)}"
    if raw_cfg.get("headless", None) is not None:
        requested_headless = _parse_bool(raw_cfg.headless, "headless")

    for arg in overrides:
        clean = arg.lstrip("+")
        if clean.startswith("device="):
            requested_device = clean.split("=", 1)[1]
        elif clean.startswith("sim.device="):
            requested_device = clean.split("=", 1)[1]
        elif clean.startswith("gpu="):
            gpu_id = clean.split("=", 1)[1]
            if gpu_id != "":
                requested_device = f"cuda:{int(gpu_id)}"
        elif clean.startswith("headless="):
            requested_headless = _parse_bool(
                clean.split("=", 1)[1],
                "headless",
            )
    return requested_device, requested_headless


def _apply_default_rendering_mode(args) -> None:
    """Set the default rendering preset for camera training."""
    if getattr(args, "rendering_mode", None) is None:
        args.rendering_mode = "performance"
        print("[EFnav] No rendering_mode override found, defaulting to performance")


def _configure_camera_rendering_overrides() -> None:
    """Disable temporal RTX effects that corrupt event-frame differences."""
    try:
        import carb
        import omni.replicator.core as rep

        settings = carb.settings.get_settings()
        settings.set_bool("/rtx/reflections/enabled", False)
        settings.set_bool("/rtx/indirectDiffuse/enabled", False)
        settings.set_bool("/rtx/translucency/enabled", False)
        settings.set_bool("/rtx/ambientOcclusion/enabled", False)
        settings.set_bool("/rtx/shadows/enabled", False)
        settings.set_bool("/rtx/post/dlss/enable", False)
        rep.settings.set_render_rtx_realtime(antialiasing="Off")
    except Exception as exc:
        raise RuntimeError(
            "Failed to apply the non-temporal RTX settings required by the "
            "Event-frame difference pipeline."
        ) from exc

    print("[EFnav] Applied required non-temporal camera rendering settings")


def _format_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:d}h{minutes:02d}m{sec:02d}s"
    return f"{minutes:d}m{sec:02d}s"


CFG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfg")
if args_cli.gpu_ids != _prelaunch_args.gpu_ids:
    raise RuntimeError(
        "Prelaunch and AppLauncher parsing disagree on deprecated --gpu-ids: "
        f"{_prelaunch_args.gpu_ids!r} != {args_cli.gpu_ids!r}."
    )
if args_cli.vulkan_gpu_ids != _prelaunch_args.vulkan_gpu_ids:
    raise RuntimeError(
        "Prelaunch and AppLauncher parsing disagree on --vulkan-gpu-ids: "
        f"{_prelaunch_args.vulkan_gpu_ids!r} != "
        f"{args_cli.vulkan_gpu_ids!r}."
    )

detected_gpu_count = torch.cuda.device_count()
if process_cuda_device_id >= detected_gpu_count:
    raise RuntimeError(
        f"LOCAL_RANK={torchrun_local_rank} requires CUDA logical device "
        f"{process_cuda_device_id}, but PyTorch detected only "
        f"{detected_gpu_count} visible GPUs. CUDA_VISIBLE_DEVICES="
        f"{inherited_cuda_visible!r}."
    )
if inherited_cuda_tokens is not None and detected_gpu_count != len(inherited_cuda_tokens):
    raise RuntimeError(
        "PyTorch CUDA enumeration disagrees with CUDA_VISIBLE_DEVICES: "
        f"detected {detected_gpu_count} GPUs for "
        f"{len(inherited_cuda_tokens)} entries ({inherited_cuda_visible!r})."
    )

process_cuda_token = (
    inherited_cuda_tokens[process_cuda_device_id] if inherited_cuda_tokens is not None else None
)
explicit_app_device = _explicit_app_device(sys.argv[1:])
explicit_headless = "--headless" in sys.argv[1:]
config_device, config_headless = _extract_prelaunch_settings(hydra_args, CFG_DIR)
if torchrun_world_size > 1:
    if explicit_app_device is not None:
        raise ValueError(
            "Do not pass --device to a torchrun job; rank mapping selects the CUDA device."
        )
    prelaunch_device = f"cuda:{process_cuda_device_id}"
elif split_gpu_binding:
    if explicit_app_device is not None:
        raise ValueError(
            "Do not combine --device with --vulkan-gpu-ids; the split GPU "
            "mapping owns CUDA and Vulkan device selection."
        )
    prelaunch_device = f"cuda:{process_cuda_device_id}"
else:
    prelaunch_device = explicit_app_device or config_device
if not explicit_headless and config_headless is not None:
    args_cli.headless = config_headless
args_cli.enable_cameras = True
_apply_default_rendering_mode(args_cli)
if prelaunch_device is not None:
    args_cli.device = prelaunch_device
print(
    f"[EFnav] local_rank={torchrun_local_rank}, "
    f"CUDA_VISIBLE_DEVICES={inherited_cuda_visible!r}, "
    f"CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER')!r}, "
    f"cuda_logical_device={process_cuda_device_id}, "
    f"cuda_token={process_cuda_token!r}, "
    f"vulkan_foundation_device={process_vulkan_gpu_id}, "
    f"AppLauncher device={getattr(args_cli, 'device', None)}, "
    f"headless={bool(args_cli.headless)}, cameras={bool(args_cli.enable_cameras)}, "
    f"distributed={bool(args_cli.distributed)}",
    flush=True,
)
if nofile_limits is not None:
    print(
        f"[EFnav] RLIMIT_NOFILE soft={nofile_limits[0]}, hard={nofile_limits[1]}",
        flush=True,
    )

sys.argv = [sys.argv[0]] + hydra_args

if split_gpu_binding:
    app_launcher = _SplitGpuAppLauncher(
        args_cli,
        cuda_device_id=process_cuda_device_id,
        vulkan_gpu_id=process_vulkan_gpu_id,
    )
else:
    app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
if split_gpu_binding:
    sim_app_config = getattr(app_launcher, "_sim_app_config", {})
    resolved_active_gpu = sim_app_config.get("active_gpu", None)
    resolved_physics_gpu = sim_app_config.get("physics_gpu", None)
    resolved_multi_gpu = sim_app_config.get("multi_gpu", None)
    if (
        resolved_active_gpu != process_vulkan_gpu_id
        or resolved_physics_gpu != process_cuda_device_id
        or resolved_multi_gpu is not False
    ):
        raise RuntimeError(
            "AppLauncher split GPU binding mismatch: expected "
            f"active_gpu={process_vulkan_gpu_id}, "
            f"physics_gpu={process_cuda_device_id}, multi_gpu=False; got "
            f"active_gpu={resolved_active_gpu}, "
            f"physics_gpu={resolved_physics_gpu}, "
            f"multi_gpu={resolved_multi_gpu}."
        )
    print(
        f"[EFnav] Rank {torchrun_local_rank} binding verified: "
        f"CUDA logical {process_cuda_device_id} ({process_cuda_token!r}) for "
        f"PyTorch/PhysX and Vulkan foundation {process_vulkan_gpu_id} for RTX."
    )
elif torchrun_world_size > 1:
    resolved_device_id = int(getattr(app_launcher, "device_id", -1))
    if resolved_device_id != process_cuda_device_id:
        raise RuntimeError(
            "AppLauncher GPU binding mismatch: "
            f"LOCAL_RANK={torchrun_local_rank}, expected CUDA GPU "
            f"{process_cuda_device_id}, device_id={resolved_device_id}."
        )
    print(
        f"[EFnav] Rank {torchrun_local_rank} simulation/rendering binding "
        f"verified on CUDA GPU {resolved_device_id}."
    )

if args_cli.gpu_binding_check:
    print(
        f"[EFnav] GPU launch/config smoke check completed for rank "
        f"{torchrun_local_rank}; confirm this rank's [gpu.foundation] Bus-ID "
        "before formal training. Closing SimulationApp before environment creation.",
        flush=True,
    )
    simulation_app.close(wait_for_replicator=False)
    raise SystemExit(0)

_configure_camera_rendering_overrides()

from torchrl.envs.utils import ExplorationType, set_exploration_type
from torch.nn.parallel import DistributedDataParallel

from train.curriculum import CurriculumController
from train.distributed import DistributedContext
from train.go2_nav_env import Go2NavRLEnv
from train.ppo import PPO
from train.async_rgb_event_fusion import ObservationHistory
from train.utils import EpisodeStats


class _InactiveRun:
    id = "non_main_rank"
    dir = None

    def log(self, _data) -> None:
        return None


def _close_training_runtime(env, distributed: DistributedContext) -> None:
    """Best-effort shutdown after all distributed collectives have finished."""
    try:
        distributed.close()
    except Exception as exc:
        print(f"[EFnav][rank {distributed.rank}] Distributed close warning: {exc}")
    try:
        env.close()
    except Exception as exc:
        print(f"[EFnav][rank {distributed.rank}] Environment close warning: {exc}")
    try:
        simulation_app.close(wait_for_replicator=False)
    except Exception as exc:
        print(f"[EFnav][rank {distributed.rank}] SimulationApp close warning: {exc}")


def _exit_curriculum_stage(
    run,
    info: dict,
    distributed: DistributedContext,
    *,
    wandb_timeout_s: float = 30.0,
) -> None:
    """Exit a completed stage without allowing Isaac teardown to hang."""
    if distributed.is_main:
        import threading

        error = []

        def finish_wandb() -> None:
            try:
                run.log(info)
                wandb.finish()
            except Exception as exc:
                error.append(exc)

        worker = threading.Thread(target=finish_wandb, daemon=True)
        worker.start()
        worker.join(timeout=max(float(wandb_timeout_s), 0.0))
        if worker.is_alive():
            print(
                "[EFnav] W&B stage-finalization timeout; continuing with "
                "the already-persisted curriculum hand-off.",
                flush=True,
            )
        elif error:
            print(f"[EFnav] W&B stage-finalization warning: {error[0]}", flush=True)

    # Ranks have synchronized the checkpoint. Bypass Kit teardown to avoid hanging on exit.
    print(
        f"[EFnav][rank {distributed.rank}] Curriculum hand-off complete; exiting worker process.",
        flush=True,
    )
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(0)


_CORE_EPISODE_STAT_NAMES = (
    "return",
    "episode_len",
    "reach_goal",
    "collision",
    "static_collision",
    "dynamic_collision",
    "truncated",
    "out_of_bounds",
    "is_fallen",
)
_CORE_TRAIN_STAT_KEYS = {f"stats.{name}" for name in _CORE_EPISODE_STAT_NAMES}


class SyncDataCollector:
    def __init__(
        self,
        env,
        policy,
        frames_per_batch: int,
        total_frames: int,
        device: str = "cuda:0",
    ):
        self.env = env
        self.policy = policy
        self.frames_per_batch = frames_per_batch
        self.total_frames = total_frames
        self.device = device
        self._frames = 0
        self._fps = 0.0
        self._last_rollout_time_s = 0.0
        self._current_obs = None
        self._history = ObservationHistory(policy, env.num_envs, device)

    def __iter__(self):
        return self

    def __next__(self):
        if self._frames >= self.total_frames:
            raise StopIteration
        import time

        start_time = time.perf_counter()
        data = self._collect_rollout()
        elapsed = time.perf_counter() - start_time
        self._last_rollout_time_s = elapsed
        self._fps = self.frames_per_batch / elapsed if elapsed > 0 else 0
        self._frames += self.frames_per_batch
        return data

    def _collect_rollout(self):
        num_steps = self.frames_per_batch // self.env.num_envs
        obs_list = []
        value_list = []
        log_prob_list = []
        reward_list = []
        done_list = []
        terminated_list = []
        truncated_list = []
        truncated_value_overrides = []
        stats_list = []
        reward_component_values = {}

        if self._current_obs is None:
            self._current_obs = self.env.reset()
            self._history.reset()

        self._history.prune()
        obs = self._current_obs

        for _ in range(num_steps):
            obs = self._history.attach(obs)
            with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
                obs = self.policy(obs)

            rollout_obs = obs.select(
                "_history_rgb_ids",
                "_history_rgb_ages",
                "_history_event_ids",
                "_history_event_ages",
                ("agents", "observation", "state"),
                ("agents", "action_normalized"),
            ).clone()
            obs_list.append(rollout_obs)
            value_list.append(obs["state_value"].clone())
            log_prob_list.append(obs["sample_log_prob"].clone())

            next_obs_td = self.env.step(obs)
            reward_list.append(next_obs_td["agents", "reward"].clone())
            done_list.append(next_obs_td["done"].clone())
            terminated_list.append(next_obs_td["terminated"].clone())
            truncated_list.append(next_obs_td["truncated"].clone())
            if "stats" in next_obs_td.keys():
                stats_list.append(next_obs_td["stats"].clone())

            bootstrap_mask = next_obs_td["truncated"] & ~next_obs_td["terminated"]
            if bootstrap_mask.any():
                with torch.no_grad():
                    trunc_obs = self._history.attach(next_obs_td["next"].clone(), previous=obs)
                    self.policy.feature_extractor(trunc_obs)
                    self.policy.critic(trunc_obs)
                    truncated_value_overrides.append(trunc_obs["state_value"].clone())
            else:
                truncated_value_overrides.append(None)

            if hasattr(self.env, "reward_components"):
                for k, v in self.env.reward_components.items():
                    value = torch.as_tensor(v, device=self.device).detach()
                    reward_component_values.setdefault(k, []).append(value)

            self._history.advance(obs, next_obs_td["done"])
            obs = next_obs_td["rollout_next"]

        from tensordict import TensorDict

        rollout = TensorDict({}, batch_size=[self.env.num_envs, num_steps])
        for key in obs_list[0].keys(True, True):
            values = [o[key] for o in obs_list]
            rollout[key] = torch.stack(values, dim=1)
        rollout["state_value"] = torch.stack(value_list, dim=1)
        rollout["sample_log_prob"] = torch.stack(log_prob_list, dim=1)

        with torch.no_grad():
            final_obs = obs.clone()
            final_obs = self._history.attach(final_obs)
            self.policy.feature_extractor(final_obs)
            self.policy.critic(final_obs)
            final_state_value = final_obs["state_value"].clone()

        next_state_values = value_list[1:] + [final_state_value]
        next_state_value = torch.stack(next_state_values, dim=1)
        terminated_mask = torch.stack(terminated_list, dim=1)
        truncated_mask = torch.stack(truncated_list, dim=1)
        for t, override in enumerate(truncated_value_overrides):
            if override is not None:
                mask = truncated_mask[:, t] & ~terminated_mask[:, t]
                next_state_value[:, t] = torch.where(mask, override, next_state_value[:, t])
        next_state_value = next_state_value * (~terminated_mask).float()
        rollout["next_state_value"] = next_state_value
        next_rollout = TensorDict({}, batch_size=[self.env.num_envs, num_steps])
        next_rollout["agents", "reward"] = torch.stack(reward_list, dim=1)
        next_rollout["done"] = torch.stack(done_list, dim=1)
        next_rollout["terminated"] = terminated_mask
        next_rollout["truncated"] = truncated_mask
        rollout["next"] = next_rollout
        rollout["terminated"] = next_rollout["terminated"]
        rollout["done"] = next_rollout["done"]
        rollout["truncated"] = next_rollout["truncated"]
        if stats_list:
            for key in stats_list[0].keys(True, True):
                values = [s[key] for s in stats_list]
                stacked = torch.stack(values, dim=1)
                if isinstance(key, tuple):
                    rollout[key] = stacked
                else:
                    rollout[("stats", key)] = stacked

        self._current_obs = obs

        self._reward_component_stats = {
            key: (
                torch.stack(values, dim=0).float().sum(),
                sum(value.numel() for value in values),
            )
            for key, values in reward_component_values.items()
        }

        return rollout


def _apply_curriculum_stage(cfg: DictConfig, stage) -> None:
    if stage is None:
        return

    if cfg.get("env", None) is not None:
        cfg.env.curriculum_stage_name = str(
            stage.get("name", cfg.env.get("curriculum_stage_name", "stage"))
        )
        cfg.env.num_obstacles = int(stage.get("static_obstacles", cfg.env.get("num_obstacles", 0)))
        floor_color_profile = stage.get("floor_color_profile", None)
        if floor_color_profile is not None:
            cfg.env.floor_color_profile = str(floor_color_profile)
        obstacle_color_profile = stage.get("obstacle_color_profile", None)
        if obstacle_color_profile is not None:
            cfg.env.obstacle_color_profile = str(obstacle_color_profile)
        low_contrast_probability = stage.get("obstacle_low_contrast_probability", None)
        if low_contrast_probability is not None:
            cfg.env.obstacle_low_contrast_probability = float(low_contrast_probability)

    if cfg.get("env_dyn", None) is not None:
        cfg.env_dyn.num_obstacles = int(
            stage.get("dynamic_obstacles", cfg.env_dyn.get("num_obstacles", 0))
        )
        vel_range = stage.get("dynamic_vel_range", None)
        if vel_range is not None:
            cfg.env_dyn.vel_range = [float(v) for v in vel_range]

    light_profile = stage.get("rgb_light_profile", None)
    if light_profile is not None and cfg.get("rgb", None) is not None:
        light_aug = cfg.rgb.get("light_augmentation", None)
        if light_aug is not None:
            cfg.rgb.light_augmentation.profile = str(light_profile)


def _safe_filename_part(value) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value)).strip("_")
    return safe or "stage"


def _resolve_curriculum_state_dir(cfg: DictConfig) -> str:
    state_dir = str(cfg.curriculum.get("state_dir", "curriculum_runs"))
    if os.path.isabs(state_dir):
        return state_dir

    try:
        from hydra.utils import get_original_cwd

        base_dir = get_original_cwd()
    except Exception:
        base_dir = os.getcwd()

    return os.path.abspath(os.path.join(base_dir, state_dir))


def _set_policy_checkpoint_progress(
    policy,
    *,
    frames_per_rank: int,
    frames_per_batch: int,
    training_epoch_num: int,
    num_minibatches: int,
) -> None:
    """Record training progress in checkpoint metadata."""
    frames_per_rank = int(frames_per_rank)
    frames_per_batch = int(frames_per_batch)
    if frames_per_rank < 0 or frames_per_batch <= 0:
        raise ValueError(
            "Checkpoint progress requires non-negative frames and a positive frames_per_batch."
        )
    if frames_per_rank % frames_per_batch != 0:
        raise ValueError(
            "Checkpoint frames_per_rank must align with a complete rollout: "
            f"frames={frames_per_rank}, frames_per_batch={frames_per_batch}."
        )
    training_iterations = frames_per_rank // frames_per_batch
    policy.runtime_metadata["checkpoint_progress"] = {
        "frames_per_rank": frames_per_rank,
        "training_iterations": training_iterations,
        "minibatch_updates": (training_iterations * int(training_epoch_num) * int(num_minibatches)),
    }


def _save_curriculum_promotion_state(
    policy,
    cfg: DictConfig,
    run,
    curriculum: CurriculumController,
    eval_info: dict,
    frames_per_rank: int,
    frames_per_rank_offset: int,
    training_iterations: int,
    stage_training_iterations: int,
    world_size: int,
    envs_per_rank: int,
):
    completed_idx = curriculum.stage_index - 1
    next_idx = curriculum.stage_index
    if completed_idx < 0 or completed_idx >= len(curriculum.stages):
        raise RuntimeError(f"Invalid completed curriculum stage index: {completed_idx}")

    completed_stage = curriculum.stages[completed_idx]
    next_stage = curriculum.current_stage
    completed_name = str(completed_stage.get("name", f"stage_{completed_idx}"))
    next_name = str(next_stage.get("name", f"stage_{next_idx}"))

    static_n = int(completed_stage.get("static_obstacles", 0))
    dynamic_n = int(completed_stage.get("dynamic_obstacles", 0))
    reach_pct = int(round(float(completed_stage.get("promote_reach_goal", 0.0)) * 100.0))

    run_id = str(getattr(run, "id", None) or cfg.wandb.get("run_id", None) or "wandb_disabled")
    state_root = _resolve_curriculum_state_dir(cfg)
    state_dir = os.path.join(state_root, run_id)
    os.makedirs(state_dir, exist_ok=True)

    safe_completed_name = _safe_filename_part(completed_name)
    safe_next_name = _safe_filename_part(next_name)
    ckpt_name = (
        f"ckpt_solved_stage{completed_idx}_{safe_completed_name}"
        f"_s{static_n}_d{dynamic_n}_rg{reach_pct}"
        f"_to_stage{next_idx}_{safe_next_name}.pt"
    )
    checkpoint_dir = getattr(run, "dir", None) or state_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.abspath(os.path.join(checkpoint_dir, ckpt_name))
    _set_policy_checkpoint_progress(
        policy,
        frames_per_rank=frames_per_rank,
        frames_per_batch=(int(envs_per_rank) * int(cfg.algo.training_frame_num)),
        training_epoch_num=int(cfg.algo.training_epoch_num),
        num_minibatches=int(cfg.algo.num_minibatches),
    )
    torch.save(policy.state_dict(), checkpoint_path)

    metadata = {
        "metadata_schema_version": 2,
        "promoted": True,
        "completed_stage": completed_idx,
        "completed_name": completed_name,
        "next_stage": next_idx,
        "next_name": next_name,
        "checkpoint_path": checkpoint_path,
        "frames_per_rank": int(frames_per_rank),
        "frames_per_rank_offset": int(frames_per_rank_offset),
        "global_env_frames": int(frames_per_rank) * int(world_size),
        "training_iterations": int(training_iterations),
        "stage_training_iterations": int(stage_training_iterations),
        "minibatch_updates": (
            int(training_iterations)
            * int(cfg.algo.training_epoch_num)
            * int(cfg.algo.num_minibatches)
        ),
        "stage_minibatch_updates": (
            int(stage_training_iterations)
            * int(cfg.algo.training_epoch_num)
            * int(cfg.algo.num_minibatches)
        ),
        "world_size": int(world_size),
        "envs_per_rank": int(envs_per_rank),
        "training_frame_num": int(cfg.algo.training_frame_num),
        "training_epoch_num": int(cfg.algo.training_epoch_num),
        "num_minibatches": int(cfg.algo.num_minibatches),
        "frames_per_batch_per_rank": (int(envs_per_rank) * int(cfg.algo.training_frame_num)),
        "global_train_step": int(training_iterations),
        "stage_train_step": int(stage_training_iterations),
        "wandb_run_id": run_id,
        "wandb_project": cfg.wandb.get("project", None),
        "wandb_entity": cfg.wandb.get("entity", None),
        "eval_reach_goal": float(eval_info.get("eval/stats.reach_goal", 0.0)),
        "eval_collision": float(eval_info.get("eval/stats.collision", 0.0)),
        "eval_return": float(eval_info.get("eval/stats.return", 0.0)),
        "eval_episode_len": float(eval_info.get("eval/stats.episode_len", 0.0)),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    metadata_path = os.path.join(
        state_dir,
        f"curriculum_meta_stage{completed_idx}_to_{next_idx}.json",
    )
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return checkpoint_path, metadata_path, metadata


def _save_curriculum_completion_state(
    policy,
    cfg: DictConfig,
    run,
    curriculum: CurriculumController,
    eval_info: dict,
    frames_per_rank: int,
    frames_per_rank_offset: int,
    training_iterations: int,
    stage_training_iterations: int,
    world_size: int,
    envs_per_rank: int,
):
    """Persist a verifiable terminal-stage completion hand-off."""
    completed_idx = int(curriculum.stage_index)
    if completed_idx != len(curriculum.stages) - 1 or not curriculum.completed:
        raise RuntimeError(
            "Final curriculum completion can only be saved after the last stage is solved."
        )
    completed_stage = curriculum.current_stage
    completed_name = str(completed_stage.get("name", f"stage_{completed_idx}"))
    static_n = int(completed_stage.get("static_obstacles", 0))
    dynamic_n = int(completed_stage.get("dynamic_obstacles", 0))
    reach_pct = int(round(float(completed_stage.get("promote_reach_goal", 0.0)) * 100.0))

    run_id = str(getattr(run, "id", None) or cfg.wandb.get("run_id", None) or "wandb_disabled")
    state_root = _resolve_curriculum_state_dir(cfg)
    state_dir = os.path.join(state_root, run_id)
    os.makedirs(state_dir, exist_ok=True)
    checkpoint_dir = getattr(run, "dir", None) or state_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.abspath(
        os.path.join(
            checkpoint_dir,
            (
                f"ckpt_solved_final_stage{completed_idx}_"
                f"{_safe_filename_part(completed_name)}_s{static_n}_d{dynamic_n}_"
                f"rg{reach_pct}.pt"
            ),
        )
    )
    _set_policy_checkpoint_progress(
        policy,
        frames_per_rank=frames_per_rank,
        frames_per_batch=(int(envs_per_rank) * int(cfg.algo.training_frame_num)),
        training_epoch_num=int(cfg.algo.training_epoch_num),
        num_minibatches=int(cfg.algo.num_minibatches),
    )
    torch.save(policy.state_dict(), checkpoint_path)

    metadata = {
        "metadata_schema_version": 2,
        "promoted": False,
        "completed": True,
        "completion_type": "final_stage",
        "completed_stage": completed_idx,
        "completed_name": completed_name,
        "next_stage": None,
        "next_name": None,
        "checkpoint_path": checkpoint_path,
        "frames_per_rank": int(frames_per_rank),
        "frames_per_rank_offset": int(frames_per_rank_offset),
        "global_env_frames": int(frames_per_rank) * int(world_size),
        "training_iterations": int(training_iterations),
        "stage_training_iterations": int(stage_training_iterations),
        "minibatch_updates": (
            int(training_iterations)
            * int(cfg.algo.training_epoch_num)
            * int(cfg.algo.num_minibatches)
        ),
        "stage_minibatch_updates": (
            int(stage_training_iterations)
            * int(cfg.algo.training_epoch_num)
            * int(cfg.algo.num_minibatches)
        ),
        "world_size": int(world_size),
        "envs_per_rank": int(envs_per_rank),
        "training_frame_num": int(cfg.algo.training_frame_num),
        "training_epoch_num": int(cfg.algo.training_epoch_num),
        "num_minibatches": int(cfg.algo.num_minibatches),
        "frames_per_batch_per_rank": (int(envs_per_rank) * int(cfg.algo.training_frame_num)),
        "global_train_step": int(training_iterations),
        "stage_train_step": int(stage_training_iterations),
        "wandb_run_id": run_id,
        "wandb_project": cfg.wandb.get("project", None),
        "wandb_entity": cfg.wandb.get("entity", None),
        "eval_reach_goal": float(eval_info.get("eval/stats.reach_goal", 0.0)),
        "eval_collision": float(eval_info.get("eval/stats.collision", 0.0)),
        "eval_return": float(eval_info.get("eval/stats.return", 0.0)),
        "eval_episode_len": float(eval_info.get("eval/stats.episode_len", 0.0)),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    metadata_path = os.path.join(
        state_dir,
        f"curriculum_meta_stage{completed_idx}_complete.json",
    )
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return checkpoint_path, metadata_path, metadata


def _curriculum_stage_lr_scale(stage) -> float:
    if stage is None:
        return 1.0

    lr_scale = float(stage.get("lr_scale", 1.0))
    if lr_scale <= 0.0:
        stage_name = str(stage.get("name", "unknown"))
        raise ValueError(f"curriculum stage '{stage_name}' has non-positive lr_scale={lr_scale}")
    return lr_scale


def _reset_policy_lrs_for_stage(policy, cfg: DictConfig, stage) -> dict:
    lr_scale = _curriculum_stage_lr_scale(stage)
    scaled_lrs = {
        "feature_extractor": float(cfg.algo.feature_extractor.learning_rate) * lr_scale,
        "actor": float(cfg.algo.actor.learning_rate) * lr_scale,
        "critic": float(cfg.algo.critic.learning_rate) * lr_scale,
    }

    stage_lrs = {
        policy.feature_extractor_optim: scaled_lrs["feature_extractor"],
        policy.actor_optim: scaled_lrs["actor"],
        policy.critic_optim: scaled_lrs["critic"],
    }
    for optimizer, stage_lr in stage_lrs.items():
        for param_group in optimizer.param_groups:
            group_lr = (
                float(param_group["base_lr"]) * lr_scale if "base_lr" in param_group else stage_lr
            )
            param_group["lr"] = group_lr
            param_group["initial_lr"] = group_lr

    policy.fe_scheduler = policy._build_lr_scheduler(policy.feature_extractor_optim)
    policy.actor_scheduler = policy._build_lr_scheduler(policy.actor_optim)
    policy.critic_scheduler = policy._build_lr_scheduler(policy.critic_optim)
    stage_name = "disabled" if stage is None else str(stage.get("name", "unknown"))
    print(
        f"[EFnav] LR schedulers reset for stage '{stage_name}': "
        f"lr_scale={lr_scale:.3f}, "
        f"feature_extractor={scaled_lrs['feature_extractor']:.3e}, "
        f"actor={scaled_lrs['actor']:.3e}, "
        f"critic={scaled_lrs['critic']:.3e}"
    )
    return scaled_lrs


def _create_training_env(cfg: DictConfig):
    print("[EFnav] Creating Go2NavRL environment...")
    env = Go2NavRLEnv(cfg, headless=cfg.headless)
    env.set_seed(cfg.seed)
    env.train()
    return env


def _episode_stats_from_env(env) -> EpisodeStats:
    episode_stats_keys = [
        k for k in env.observation_spec.keys(True, True) if isinstance(k, tuple) and k[0] == "stats"
    ]
    return EpisodeStats(episode_stats_keys)


def _validate_training_loop_config(cfg: DictConfig) -> None:
    """Reject invalid loop controls before allocating the training scene."""
    positive_integers = {
        "num_envs": cfg.num_envs,
        "env.num_envs": cfg.env.num_envs,
        "max_episode_length": cfg.max_episode_length,
        "decimation": cfg.decimation,
        "max_frame_num": cfg.max_frame_num,
        "eval_interval": cfg.eval_interval,
        "algo.training_frame_num": cfg.algo.training_frame_num,
        "algo.training_epoch_num": cfg.algo.training_epoch_num,
        "algo.num_minibatches": cfg.algo.num_minibatches,
    }
    invalid = [f"{name}={value!r}" for name, value in positive_integers.items() if int(value) <= 0]
    if invalid:
        raise ValueError("Training loop fields must be positive integers: " + ", ".join(invalid))
    if int(cfg.num_envs) != int(cfg.env.num_envs):
        raise ValueError(
            f"num_envs={cfg.num_envs} disagrees with env.num_envs={cfg.env.num_envs}; "
            "override the top-level num_envs only."
        )
    if int(cfg.algo.num_minibatches) > int(cfg.env.num_envs):
        raise ValueError("Window replay requires num_minibatches <= envs per rank.")
    sim_dt = float(cfg.sim_dt)
    if not math.isfinite(sim_dt) or sim_dt <= 0.0:
        raise ValueError(f"sim_dt must be positive and finite, got {cfg.sim_dt!r}.")


CFG_PATH = os.path.join(os.path.dirname(__file__), "cfg")


@hydra.main(config_path=CFG_PATH, config_name="train", version_base=None)
def main(cfg: DictConfig):
    if args_cli.num_envs is not None:
        cfg.num_envs = args_cli.num_envs
        cfg.env.num_envs = args_cli.num_envs
        cfg.distributed.envs_per_rank = args_cli.num_envs
    cfg.headless = bool(args_cli.headless)

    if int(cfg.env.max_episode_length) != int(cfg.max_episode_length):
        raise ValueError(
            "Episode horizon has two conflicting values: "
            f"max_episode_length={cfg.max_episode_length}, "
            f"env.max_episode_length={cfg.env.max_episode_length}. "
            "Override the top-level max_episode_length only."
        )
    if cfg.get("sim", None) is not None:
        if float(cfg.sim.dt) != float(cfg.sim_dt):
            raise ValueError(
                f"sim.dt={cfg.sim.dt} disagrees with authoritative "
                f"sim_dt={cfg.sim_dt}. Override sim_dt only."
            )
        if int(cfg.sim.decimation) != int(cfg.decimation):
            raise ValueError(
                f"sim.decimation={cfg.sim.decimation} disagrees with "
                f"authoritative decimation={cfg.decimation}. "
                "Override decimation only."
            )

    launcher_device = getattr(args_cli, "device", None)
    if launcher_device is not None:
        fallback_device = str(launcher_device)
    elif cfg.get("gpu", None) is not None:
        fallback_device = f"cuda:{int(cfg.gpu)}"
    elif cfg.get("device", None) is not None:
        fallback_device = str(cfg.device)
    elif cfg.get("sim", None) is not None and cfg.sim.get("device", None) is not None:
        fallback_device = str(cfg.sim.device)
    else:
        fallback_device = "cuda:0"

    distributed = DistributedContext.initialize(
        cfg.get("distributed", None),
        fallback_device=fallback_device,
    )
    cfg.distributed.enabled = distributed.enabled
    if distributed.enabled:
        envs_per_rank = int(cfg.distributed.envs_per_rank)
        if envs_per_rank <= 0:
            raise ValueError("distributed.envs_per_rank must be positive.")
        cfg.num_envs = envs_per_rank
        cfg.env.num_envs = envs_per_rank

    cfg.device = str(distributed.device)
    if cfg.get("sim", None) is not None:
        cfg.sim.device = cfg.device

    _validate_training_loop_config(cfg)
    policy_hz = 1.0 / (float(cfg.sim_dt) * int(cfg.decimation))
    if (
        abs(policy_hz - 50.0) > 1e-6
        or abs(float(cfg.rgb.capture_hz) - 10.0) > 1e-6
        or abs(float(cfg.event.capture_hz) - 50.0) > 1e-6
    ):
        raise ValueError("Window Transformer requires policy/Event 50 Hz and RGB 10 Hz.")

    base_seed = int(cfg.seed)
    seed_stride = int(cfg.distributed.get("seed_stride", 100003))
    if seed_stride <= 0:
        raise ValueError("distributed.seed_stride must be positive.")
    cfg.seed = base_seed + distributed.rank * seed_stride

    if distributed.is_main:
        print("=" * 60)
        print("[EFnav] Configuration:")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg))
        print("=" * 60)

    run_mode = "HEADLESS" if cfg.headless else "GUI"
    print(
        f"[EFnav][rank {distributed.rank}/{distributed.world_size}] "
        f"Starting {run_mode} training on {cfg.device} with "
        f"{cfg.env.num_envs} local environments and seed {cfg.seed}."
    )

    curriculum = CurriculumController(cfg.get("curriculum", None))
    if curriculum.enabled:
        _apply_curriculum_stage(cfg, curriculum.current_stage)
        print(
            f"[EFnav] Curriculum enabled: stage={curriculum.stage_index} "
            f"({curriculum.current_stage_name}), "
            f"static={cfg.env.num_obstacles}, dynamic={cfg.env_dyn.num_obstacles}, "
            f"rgb_light={cfg.rgb.light_augmentation.profile}, "
            f"floor_color={cfg.env.get('floor_color_profile', 'none')}, "
            f"obstacle_color={cfg.env.get('obstacle_color_profile', 'none')}, "
            f"low_contrast={float(cfg.env.get('obstacle_low_contrast_probability', 0.0)):.2f}"
        )

    checkpoint_path = cfg.get("checkpoint", None)
    frames_per_rank_offset = int(cfg.get("frames_per_rank_offset", 0))
    if frames_per_rank_offset < 0:
        raise ValueError("frames_per_rank_offset must be non-negative.")
    resume_world_size_cfg = cfg.get("resume_world_size", None)
    if frames_per_rank_offset > 0:
        if not checkpoint_path:
            raise ValueError("frames_per_rank_offset is non-zero but no checkpoint was provided.")
        if resume_world_size_cfg is None:
            raise ValueError(
                "Resuming with a non-zero frames_per_rank_offset requires "
                "resume_world_size from the checkpoint metadata."
            )
        resume_world_size = int(resume_world_size_cfg)
        if resume_world_size != distributed.world_size:
            raise ValueError(
                "Changing world size during curriculum resume is not supported: "
                f"checkpoint world_size={resume_world_size}, current "
                f"world_size={distributed.world_size}."
            )
    elif resume_world_size_cfg is not None:
        resume_world_size = int(resume_world_size_cfg)
        if resume_world_size != distributed.world_size:
            raise ValueError(
                f"resume_world_size={resume_world_size} does not match current "
                f"world_size={distributed.world_size}."
            )
    resume_frames_per_batch = int(cfg.env.num_envs) * int(cfg.algo.training_frame_num)
    if frames_per_rank_offset % resume_frames_per_batch != 0:
        raise ValueError(
            "frames_per_rank_offset must align with one complete PPO rollout: "
            f"offset={frames_per_rank_offset}, "
            f"frames_per_batch_per_rank={resume_frames_per_batch}."
        )
    max_frames_per_rank = int(cfg.max_frame_num)
    remaining_frames_per_rank = max_frames_per_rank - frames_per_rank_offset
    if remaining_frames_per_rank < 0:
        raise ValueError(
            "frames_per_rank_offset exceeds max_frame_num: "
            f"offset={frames_per_rank_offset}, max={max_frames_per_rank}."
        )
    if remaining_frames_per_rank % resume_frames_per_batch != 0:
        raise ValueError(
            "The remaining per-rank frame budget must contain complete PPO "
            "rollouts; otherwise the collector would overshoot max_frame_num. "
            f"remaining={remaining_frames_per_rank}, "
            f"frames_per_batch_per_rank={resume_frames_per_batch}."
        )
    if checkpoint_path and bool(cfg.algo.feature_extractor.get("rgb_pretrained", False)):
        print(
            "[EFnav] Checkpoint is set; disabling rgb_pretrained init "
            "because checkpoint weights will be loaded."
        )
        cfg.algo.feature_extractor.rgb_pretrained = False

    wandb_run_id = cfg.wandb.get("run_id", None)
    if wandb_run_id is not None:
        wandb_run_id = str(wandb_run_id)

    if distributed.is_main:
        run = wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}/{datetime.datetime.now().strftime('%m-%d_%H-%M')}",
            entity=cfg.wandb.entity,
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=cfg.wandb.mode,
            id=wandb_run_id,
            resume="allow" if wandb_run_id else None,
        )
    else:
        run = _InactiveRun()
    configured_checkpoint_dir = cfg.get("checkpoint_dir", None)
    checkpoint_dir = str(
        configured_checkpoint_dir
        or getattr(run, "dir", None)
        or os.path.join(os.getcwd(), "checkpoints")
    )
    if not os.path.isabs(checkpoint_dir):
        try:
            from hydra.utils import get_original_cwd

            checkpoint_dir = os.path.join(get_original_cwd(), checkpoint_dir)
        except Exception:
            checkpoint_dir = os.path.abspath(checkpoint_dir)
    checkpoint_dir = os.path.abspath(checkpoint_dir)
    if distributed.is_main:
        os.makedirs(checkpoint_dir, exist_ok=True)
        print(f"[EFnav] Checkpoint directory: {checkpoint_dir}")
        try:
            wandb.define_metric("global_train_step")
            wandb.define_metric("*", step_metric="global_train_step")
            wandb.define_metric("stage_train_step")
            wandb.define_metric("env_frames")
        except Exception as define_metric_exc:
            print(f"[EFnav] wandb metric definition warning: {define_metric_exc}")
    distributed.barrier()

    frames_per_batch = cfg.env.num_envs * cfg.algo.training_frame_num
    env = _create_training_env(cfg)

    print("[EFnav] Creating PPO policy...")
    torch.manual_seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(base_seed)
    policy = PPO(cfg.algo, env.observation_spec, env.action_spec, cfg.device)
    policy.runtime_metadata = {
        "fusion_contract": str(policy.fusion_contract),
        "event_schema_version": int(cfg.event.schema_version),
        "event_backend": str(cfg.event.backend),
        "event_capture_transport": "isaaclab_tiled_hdr",
        "event_processor_class": "dvs_gen.dvs.BatchedMultiCamProcessor",
        "event_temporal_mode": str(cfg.event.temporal_mode),
        "event_upstream_repository": str(cfg.event.upstream.repository),
        "event_upstream_commit": str(cfg.event.upstream.commit),
        "event_config": OmegaConf.to_container(cfg.event, resolve=True),
        "rgb_geometry": {
            "native_height": int(cfg.rgb.native_height),
            "native_width": int(cfg.rgb.native_width),
            "observation_height": int(cfg.rgb.observation_height),
            "observation_width": int(cfg.rgb.observation_width),
            "capture_hz": float(cfg.rgb.capture_hz),
        },
        "event_camera_geometry": {
            "horizontal_fov_deg": float(cfg.event.horizontal_fov_deg),
            "position_m": list(cfg.event.position_m),
            "quaternion_wxyz": list(cfg.event.quaternion_wxyz),
        },
        "rgb_camera_geometry": {
            "horizontal_fov_deg": float(cfg.rgb.horizontal_fov_deg),
            "position_m": list(cfg.rgb.position_m),
            "quaternion_wxyz": list(cfg.rgb.quaternion_wxyz),
        },
        "training_stage": {
            "stage_id": int(curriculum.stage_index) if curriculum.enabled else -1,
            "stage_name": (
                str(curriculum.current_stage_name) if curriculum.enabled else "disabled"
            ),
            "static_obstacles": int(cfg.env.num_obstacles),
            "dynamic_obstacles": int(cfg.env_dyn.num_obstacles),
            "dynamic_vel_range": [float(value) for value in cfg.env_dyn.vel_range],
            "rgb_light_profile": str(cfg.rgb.light_augmentation.profile),
            "floor_color_profile": str(cfg.env.floor_color_profile),
            "obstacle_color_profile": str(cfg.env.obstacle_color_profile),
            "unlit_display_colors": bool(cfg.env.get("unlit_display_colors", False)),
            "obstacle_low_contrast_probability": float(cfg.env.obstacle_low_contrast_probability),
            "reward_weights": dict(env.reward_weights),
            "lr_scale": float(
                curriculum.current_stage.get("lr_scale", 1.0) if curriculum.enabled else 1.0
            ),
        },
        "dynamic_prediction": {
            "motion_model": "constant_body_twist_se2_v1",
            "prediction_times_s": [float(value) for value in env.dynamic_prediction_times],
            "safe_clearance_m": float(env.dynamic_prediction_safe_clearance),
        },
        "distributed": {
            "world_size": int(distributed.world_size),
            "envs_per_rank": int(cfg.env.num_envs),
            "frames_per_rank_offset": int(frames_per_rank_offset),
            "global_env_frames_offset": int(frames_per_rank_offset) * int(distributed.world_size),
        },
        "temporal_training": {
            "fusion_contract": str(policy.fusion_contract),
            "rollout_length": int(cfg.algo.training_frame_num),
            "replay_mode": str(policy.replay_contract),
            "window_steps": int(policy.window_steps),
            "dense_steps": int(policy.dense_steps),
            "sparse_stride_steps": int(policy.sparse_stride_steps),
            "dim": int(policy.temporal_dim),
            "rgb_feature_cache": False,
        },
        "ppo_training": {
            "training_epoch_num": int(cfg.algo.training_epoch_num),
            "num_minibatches": int(cfg.algo.num_minibatches),
            "actor_clip_ratio": float(cfg.algo.actor.clip_ratio),
            "critic_clip_ratio": float(cfg.algo.critic.clip_ratio),
            "action_limit": float(cfg.algo.actor.action_limit),
            "entropy_loss_coefficient": float(cfg.algo.entropy_loss_coefficient),
        },
        "optimizer_schedule": {
            "rgb_learning_rate": float(cfg.algo.feature_extractor.rgb_learning_rate),
            "feature_extractor_learning_rate": float(cfg.algo.feature_extractor.learning_rate),
            "actor_learning_rate": float(cfg.algo.actor.learning_rate),
            "critic_learning_rate": float(cfg.algo.critic.learning_rate),
            "cosine_total_steps": int(cfg.algo.cosine_total_steps),
            "warmup_steps": int(cfg.algo.warmup_steps),
            "warmup_start_factor": float(cfg.algo.warmup_start_factor),
            "min_lr_factor": float(cfg.algo.min_lr_factor),
        },
        "checkpoint_progress": {
            "frames_per_rank": int(frames_per_rank_offset),
            "training_iterations": (int(frames_per_rank_offset) // int(frames_per_batch)),
            "minibatch_updates": (
                int(frames_per_rank_offset)
                // int(frames_per_batch)
                * int(cfg.algo.training_epoch_num)
                * int(cfg.algo.num_minibatches)
            ),
        },
    }

    policy.runtime_metadata["floor_style"] = env.floor_style
    policy.runtime_metadata["locomotion"] = env.locomotion_metadata
    policy.runtime_metadata["training_config"] = OmegaConf.to_container(cfg, resolve=True)
    policy.runtime_metadata["initialization_checkpoint"] = (
        str(checkpoint_path) if checkpoint_path else None
    )
    exact_training_state_loaded = False
    if checkpoint_path:
        print(f"[EFnav] Loading checkpoint from {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        load_optimizer = bool(cfg.get("checkpoint_load_optimizer", False))
        if (
            load_optimizer
            and state_dict.get("runtime_metadata", {}).get("locomotion") != env.locomotion_metadata
        ):
            raise ValueError(
                "Exact resume requires identical locomotion metadata; "
                "use checkpoint_load_optimizer=false for adaptation."
            )
        exact_training_state_loaded = policy.load_state_dict(
            state_dict,
            load_optimizer=load_optimizer,
        )
        del state_dict
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[EFnav] Checkpoint loaded successfully!")

    if curriculum.enabled and not exact_training_state_loaded:
        _reset_policy_lrs_for_stage(policy, cfg, curriculum.current_stage)

    ddp_policy = None
    if distributed.enabled:
        ddp_device_id = distributed.device.index
        if ddp_device_id is None:
            raise RuntimeError(f"Distributed CUDA device has no index: {distributed.device}")
        ddp_policy = DistributedDataParallel(
            policy,
            device_ids=[ddp_device_id],
            output_device=ddp_device_id,
            broadcast_buffers=False,
        )
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(cfg.seed))

    remaining_frames_per_rank = max(
        int(cfg.max_frame_num) - frames_per_rank_offset,
        0,
    )
    print(
        "[EFnav] Per-rank frame budget: "
        f"offset={frames_per_rank_offset}, "
        f"remaining={remaining_frames_per_rank}, "
        f"maximum={int(cfg.max_frame_num)}, world_size={distributed.world_size}"
    )
    collector = SyncDataCollector(
        env=env,
        policy=policy,
        frames_per_batch=frames_per_batch,
        total_frames=remaining_frames_per_rank,
        device=cfg.device,
    )

    episode_stats = _episode_stats_from_env(env)

    import time

    train_start_time = time.time()
    eval_progress_interval = max(int(cfg.get("eval_progress_interval", 100)), 1)
    early_stop_cfg = cfg.get("early_stop", None)
    early_stop_counter = 0
    early_stopped = False

    frames_per_rank = int(frames_per_rank_offset)

    print("[EFnav] Starting training loop...")

    for i, data in enumerate(collector):
        stage_frames_per_rank = int(collector._frames)
        frames_per_rank = stage_frames_per_rank + frames_per_rank_offset
        global_env_frames = frames_per_rank * distributed.world_size
        stage_training_iterations = stage_frames_per_rank // frames_per_batch
        training_iterations = frames_per_rank // frames_per_batch
        info = {
            "global_train_step": training_iterations,
            "stage_train_step": stage_training_iterations,
            "env_frames": global_env_frames,
        }
        if curriculum.enabled:
            info.update(curriculum.log_info(stage_frames_per_rank))
            info["curriculum/promoted"] = 0

        train_stats = policy.train_step(
            data,
            distributed=distributed,
            ddp_model=ddp_policy,
        )
        train_stats = distributed.mean_scalars(train_stats)

        for source_key, wandb_key in {
            "actor_loss": "actor_loss",
            "critic_loss": "critic_loss",
            "loss/entropy_term": "entropy",
            "actor_grad_norm": "actor_grad_norm",
            "critic_grad_norm": "critic_grad_norm",
            "feature_grad_norm": "feature_grad_norm",
            "explained_var": "explained_var",
            "approx_kl": "approx_kl",
        }.items():
            if source_key in train_stats:
                info[wandb_key] = train_stats[source_key]
        info["lr/actor"] = policy.actor_scheduler.get_last_lr()[0]
        info["lr/critic"] = policy.critic_scheduler.get_last_lr()[0]
        info["lr/rgb_backbone"] = policy.fe_scheduler.get_last_lr()[0]
        info["lr/feature_extractor"] = policy.fe_scheduler.get_last_lr()[1]

        episode_stats.add(data)

        local_pending_episodes = len(episode_stats)
        global_pending_episodes = distributed.sum_int(local_pending_episodes)
        flush_threshold = cfg.env.num_envs * distributed.world_size

        if global_pending_episodes >= flush_threshold:
            stats = episode_stats.pop()
            local_episode_stats = {}
            for k, v in stats.items(True, True):
                key_str = ".".join(k) if isinstance(k, tuple) else k
                if key_str not in _CORE_TRAIN_STAT_KEYS:
                    continue
                local_episode_stats[f"train/{key_str}"] = (
                    v.float().sum()
                    if v.numel() > 0
                    else torch.zeros((), device=cfg.device, dtype=torch.float32),
                    v.numel(),
                )
            global_episode_means, _ = distributed.mean_from_sums_counts(local_episode_stats)
            info.update(global_episode_means)

            episode_return = stats["stats", "return"].float().reshape(-1)
            static_collision = stats["stats", "static_collision"].bool().reshape(-1)
            dynamic_collision = stats["stats", "dynamic_collision"].bool().reshape(-1)
            any_collision = static_collision | dynamic_collision
            out_of_bounds = stats["stats", "out_of_bounds"].bool().reshape(-1)
            is_fallen = stats["stats", "is_fallen"].bool().reshape(-1)
            reached = stats["stats", "reach_goal"].bool().reshape(-1)
            truncated = stats["stats", "truncated"].bool().reshape(-1)
            outcome_masks = {
                "reach_goal": reached & ~any_collision,
                "dynamic_collision": dynamic_collision,
                "static_collision": static_collision & ~dynamic_collision,
                "truncated": (truncated & ~any_collision & ~reached & ~out_of_bounds & ~is_fallen),
                "out_of_bounds": out_of_bounds & ~any_collision,
                "fall": is_fallen & ~any_collision,
            }
            local_outcome_counts = (
                torch.stack([mask.sum() for mask in outcome_masks.values()]).detach().cpu().tolist()
            )
            local_outcome_returns = {
                f"outcome/return_{name}": (
                    episode_return[mask].sum(),
                    int(count),
                )
                for (name, mask), count in zip(
                    outcome_masks.items(),
                    local_outcome_counts,
                )
            }
            outcome_return_means, outcome_counts = distributed.mean_from_sums_counts(
                local_outcome_returns
            )
            info.update(outcome_return_means)
            info.update(
                {
                    key.replace("return_", "episodes_"): count
                    for key, count in outcome_counts.items()
                }
            )

        reward_component_stats = getattr(
            collector,
            "_reward_component_stats",
            {},
        )
        if reward_component_stats:
            reward_means, _ = distributed.mean_from_sums_counts(
                {
                    (name if name.startswith(("motion/", "dynamic/")) else f"reward/{name}"): value
                    for name, value in reward_component_stats.items()
                }
            )
            info.update(reward_means)

        del data

        if training_iterations > 0 and training_iterations % int(cfg.eval_interval) == 0:
            distributed.barrier()
            if distributed.is_main:
                print(
                    f"\n[EFnav] Evaluating at iteration {training_iterations}: "
                    f"{cfg.env.num_envs} environments/rank, "
                    f"{cfg.env.num_envs * distributed.world_size} globally."
                )
            collector._current_obs = None
            collector._history = None
            policy.set_history(None)
            env.eval()
            policy.eval()

            with set_exploration_type(ExplorationType.MEAN):
                max_eval_steps = int(cfg.max_episode_length)
                obs = env.reset()
                eval_history = ObservationHistory(policy, env.num_envs, cfg.device)
                eval_history.reset()

                eval_start_time = time.time()
                # Count only the first episode of each environment.
                eval_done_seen = torch.zeros(env.num_envs, dtype=torch.bool, device=cfg.device)
                first_episode_completion_step = None
                first_done_stats = None
                latest_stats = None
                for step_idx in range(max_eval_steps):
                    obs = eval_history.attach(obs)
                    with torch.no_grad():
                        obs = policy(obs)
                    step_result = env.step(obs)
                    done_now = step_result["done"].squeeze(-1).bool()
                    newly_done = done_now & ~eval_done_seen
                    latest_stats = step_result["stats"]
                    if first_done_stats is None:
                        first_done_stats = latest_stats.clone()
                        for key in first_done_stats.keys():
                            first_done_stats[key].zero_()
                    for key in first_done_stats.keys():
                        first_done_stats[key][newly_done] = latest_stats[key][newly_done]
                    eval_done_seen |= done_now
                    all_envs_done = bool(eval_done_seen.all().item())
                    first_cohort_just_completed = (
                        all_envs_done and first_episode_completion_step is None
                    )
                    if first_cohort_just_completed:
                        first_episode_completion_step = step_idx + 1
                    eval_history.advance(obs, step_result["done"])
                    eval_history.prune()
                    obs = step_result["rollout_next"]

                    steps_done = step_idx + 1
                    if distributed.is_main and (
                        steps_done == 1
                        or first_cohort_just_completed
                        or steps_done == max_eval_steps
                        or steps_done % eval_progress_interval == 0
                    ):
                        elapsed = time.time() - eval_start_time
                        steps_per_sec = steps_done / max(elapsed, 1e-6)
                        env_frames_per_sec = steps_per_sec * env.num_envs
                        realtime_factor = steps_per_sec / max(
                            1.0 / (cfg.sim_dt * cfg.decimation), 1e-6
                        )
                        eval_will_stop = all_envs_done
                        eta = (
                            0.0
                            if eval_will_stop
                            else (max_eval_steps - steps_done) / max(steps_per_sec, 1e-6)
                        )
                        done_count = int(eval_done_seen.sum().item())
                        print(
                            f"[EFnav] Eval progress step={steps_done}/{max_eval_steps} "
                            f"({steps_done / max_eval_steps:.1%}) "
                            f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)} "
                            f"speed={steps_per_sec:.2f} vector_steps/s "
                            f"env_fps={env_frames_per_sec:.1f} "
                            f"realtime={realtime_factor:.3f}x "
                            f"done_envs={done_count}/{env.num_envs}",
                            flush=True,
                        )

                    if all_envs_done:
                        break

                if first_done_stats is None or latest_stats is None:
                    raise RuntimeError("Evaluation produced no environment steps.")
                never_done = ~eval_done_seen

                eval_info = {}
                for key in first_done_stats.keys():
                    first_done_stats[key][never_done] = latest_stats[key][never_done]
                    first_done_data = first_done_stats[key]
                    eval_info[f"eval/stats.{key}"] = first_done_data.float().mean().item()

                del first_done_stats, latest_stats, obs, step_result
                policy.set_history(None)
                del eval_history

            env.train()
            policy.train()
            collector._current_obs = env.reset()
            collector._history = ObservationHistory(
                policy,
                env.num_envs,
                cfg.device,
            )
            collector._history.reset()

            global_eval_metrics, global_eval_count = distributed.weighted_mean_scalars(
                {key: value for key, value in eval_info.items() if key.startswith("eval/stats.")},
                local_count=env.num_envs,
            )
            eval_info.update(global_eval_metrics)

            eval_reach_goal = eval_info.get("eval/stats.reach_goal", 0)
            eval_collision = eval_info.get("eval/stats.collision", 0)

            if distributed.is_main:
                print(
                    f"[EFnav] Eval ({global_eval_count} environments): "
                    f"return={eval_info.get('eval/stats.return', 0):.2f}, "
                    f"ep_len={eval_info.get('eval/stats.episode_len', 0):.1f}, "
                    f"reach_goal={eval_reach_goal:.2%}, "
                    f"collision={eval_collision:.2%}"
                )

            for stat_name in _CORE_EPISODE_STAT_NAMES:
                key = f"eval/stats.{stat_name}"
                if key in eval_info:
                    info[key] = eval_info[key]

            if distributed.is_main:
                record = {
                    "run_id": run.id,
                    "iteration": int(training_iterations),
                    "stage": int(curriculum.stage_index) if curriculum.enabled else None,
                    "num_envs": int(global_eval_count),
                    "metrics": dict(eval_info),
                }
                with open(
                    os.path.join(checkpoint_dir, "evaluations.jsonl"), "a", encoding="utf-8"
                ) as log:
                    log.write(json.dumps(record) + "\n")
                policy.runtime_metadata["last_evaluation"] = record

            if curriculum.enabled:
                promoted = False
                curriculum_completed = False
                if distributed.is_main:
                    promoted, _ = curriculum.update(eval_info)
                    curriculum_completed = bool(curriculum.completed)
                    # Keep the evaluated stage and its scene settings on the promotion step.
                    info["curriculum/promote_counter"] = curriculum.promote_counter
                    info["curriculum/completed"] = int(curriculum_completed)
                    info["curriculum/promoted"] = int(promoted)

                if distributed.is_main and promoted:
                    stage_name = curriculum.current_stage_name
                    print(
                        f"[EFnav] Curriculum promoted to stage={curriculum.stage_index} "
                        f"({stage_name})"
                    )
                    checkpoint_path, metadata_path, metadata = _save_curriculum_promotion_state(
                        policy=policy,
                        cfg=cfg,
                        run=run,
                        curriculum=curriculum,
                        eval_info=eval_info,
                        frames_per_rank=frames_per_rank,
                        frames_per_rank_offset=frames_per_rank_offset,
                        training_iterations=training_iterations,
                        stage_training_iterations=stage_training_iterations,
                        world_size=distributed.world_size,
                        envs_per_rank=cfg.env.num_envs,
                    )
                    print(
                        f"[EFnav] STAGE {metadata['completed_stage']} COMPLETE - "
                        f"{metadata['completed_name']}"
                    )
                    print(f"[EFnav] Curriculum checkpoint saved: {checkpoint_path}")
                    print(f"[EFnav] Curriculum metadata saved: {metadata_path}")
                    print(f"[EFnav] Next stage: {metadata['next_stage']} ({metadata['next_name']})")

                if distributed.is_main and curriculum_completed:
                    checkpoint_path, metadata_path, metadata = _save_curriculum_completion_state(
                        policy=policy,
                        cfg=cfg,
                        run=run,
                        curriculum=curriculum,
                        eval_info=eval_info,
                        frames_per_rank=frames_per_rank,
                        frames_per_rank_offset=frames_per_rank_offset,
                        training_iterations=training_iterations,
                        stage_training_iterations=stage_training_iterations,
                        world_size=distributed.world_size,
                        envs_per_rank=cfg.env.num_envs,
                    )
                    print(
                        f"[EFnav] FINAL STAGE {metadata['completed_stage']} SOLVED - "
                        f"{metadata['completed_name']}"
                    )
                    print(f"[EFnav] Final curriculum checkpoint saved: {checkpoint_path}")
                    print(f"[EFnav] Completion metadata saved: {metadata_path}")

                promoted = distributed.broadcast_bool(promoted)
                curriculum_completed = distributed.broadcast_bool(curriculum_completed)
                if promoted or curriculum_completed:
                    if curriculum_completed or bool(cfg.curriculum.get("exit_on_promote", True)):
                        if distributed.is_main:
                            reason = (
                                "final curriculum completion"
                                if curriculum_completed
                                else "curriculum promotion"
                            )
                            print(
                                f"[EFnav] Exiting all ranks after {reason}.",
                                flush=True,
                            )
                        _exit_curriculum_stage(run, info, distributed)
                    raise RuntimeError(
                        "curriculum.exit_on_promote=false is not "
                        "supported with staged terrain changes. "
                        "Use run_curriculum.py so each promoted "
                        "stage starts in a fresh Isaac process."
                    )

            if distributed.is_main and early_stop_cfg is not None:
                metric_val = eval_info.get(f"eval/stats.{early_stop_cfg.metric}", 0)
                threshold = early_stop_cfg.threshold
                patience = early_stop_cfg.get("patience", 5)
                min_frames = early_stop_cfg.get("min_frames", 0)

                if metric_val >= threshold and frames_per_rank >= min_frames:
                    early_stop_counter += 1
                    print(
                        "[EFnav] Early Stop: "
                        f"{early_stop_cfg.metric}={metric_val:.4f} >= {threshold} "
                        f"({early_stop_counter}/{patience})"
                    )
                else:
                    if early_stop_counter > 0:
                        print(
                            "[EFnav] Early Stop: "
                            f"{early_stop_cfg.metric}={metric_val:.4f} < {threshold}, "
                            f"counter reset"
                        )
                    early_stop_counter = 0

                if early_stop_counter >= patience:
                    print(f"\n{'=' * 60}")
                    print("[EFnav] EARLY STOP TRIGGERED")
                    print(
                        f"[EFnav] {early_stop_cfg.metric} >= {threshold} "
                        f"for {patience} consecutive evals"
                    )
                    print(f"{'=' * 60}")
                    early_stopped = True

            early_stopped = distributed.broadcast_bool(early_stopped)

        phase_times = distributed.max_scalars(
            {
                "rollout_s": collector._last_rollout_time_s,
            }
        )
        global_frames_this_update = frames_per_batch * distributed.world_size
        info["rollout_fps"] = global_frames_this_update / max(phase_times["rollout_s"], 1.0e-9)

        if distributed.is_main:
            run.log(info)

        if distributed.is_main and i % 100 == 0:
            loss_info = (
                f"actor_loss={train_stats.get('actor_loss', 0):.4f}, "
                f"critic_loss={train_stats.get('critic_loss', 0):.4f}, "
                f"entropy={train_stats.get('policy/entropy_raw', 0):.4f}"
            )
            print(
                f"[EFnav] Iteration {training_iterations} "
                f"(stage_iteration={stage_training_iterations}), "
                f"frames_per_rank={frames_per_rank}, FPS={collector._fps:.1f}, "
                f"{loss_info}"
            )

        if early_stopped:
            break

    total_time = time.time() - train_start_time
    if distributed.is_main:
        final_stage_tag = "stage_disabled"
        if curriculum.enabled:
            final_stage_tag = (
                f"stage{curriculum.stage_index}_"
                f"{_safe_filename_part(curriculum.current_stage_name)}"
            )
        final_ckpt_path = os.path.join(
            checkpoint_dir,
            f"checkpoint_final_{final_stage_tag}.pt",
        )
        _set_policy_checkpoint_progress(
            policy,
            frames_per_rank=frames_per_rank,
            frames_per_batch=frames_per_batch,
            training_epoch_num=int(cfg.algo.training_epoch_num),
            num_minibatches=int(cfg.algo.num_minibatches),
        )
        torch.save(policy.state_dict(), final_ckpt_path)
        print(f"\n{'=' * 60}")
        if early_stopped:
            print(f"[EFnav] Training EARLY STOPPED after {total_time / 3600:.2f} hours")
        else:
            print(f"[EFnav] Training completed in {total_time / 3600:.2f} hours")
        print("[EFnav] Final checkpoint saved to:")
        print(f"  {final_ckpt_path}")
        print("[EFnav] Use this checkpoint with --checkpoint if resuming manually.")
        print(f"{'=' * 60}")
    distributed.barrier()
    if distributed.is_main:
        try:
            wandb.finish()
        except Exception as wandb_finish_exc:
            print(f"[EFnav] W&B finish warning: {wandb_finish_exc}")

    distributed.barrier()
    _close_training_runtime(env, distributed)
    print("[EFnav] Training completed!")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            try:
                torch.distributed.destroy_process_group()
            except Exception as distributed_close_exc:
                print(
                    "[EFnav] Distributed close warning while handling an "
                    f"earlier exception: {distributed_close_exc}"
                )
        try:
            simulation_app.close(wait_for_replicator=False)
        except Exception as close_exc:
            print(f"[EFnav] SimulationApp close warning: {close_exc}")
        raise
