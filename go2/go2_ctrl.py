import os
import copy

import torch
import gymnasium as gym
from isaaclab.envs import ManagerBasedEnv

from go2.go2_ctrl_cfg import unitree_go2_rough_cfg

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, RslRlOnPolicyRunnerCfg
from isaaclab_tasks.utils import get_checkpoint_path
from rsl_rl.runners import OnPolicyRunner

GO2_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(GO2_DIR)
CKPTS_DIR = os.path.join(PROJECT_ROOT, "ckpts")

base_vel_cmd_input = None


def _make_inference_runner(env, agent_cfg):
    """Build the frozen low-level policy without starting a second DDP group."""
    world_size = os.environ.get("WORLD_SIZE")
    os.environ["WORLD_SIZE"] = "1"
    try:
        return OnPolicyRunner(
            env,
            agent_cfg,
            log_dir=None,
            device=agent_cfg["device"],
        )
    finally:
        if world_size is None:
            os.environ.pop("WORLD_SIZE", None)
        else:
            os.environ["WORLD_SIZE"] = world_size


def init_base_vel_cmd(num_envs, device="cuda:0"):
    global base_vel_cmd_input
    base_vel_cmd_input = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
    print(
        "[Go2Ctrl] Initialized base_vel_cmd_input with "
        f"shape {base_vel_cmd_input.shape} on device {device}"
    )


def set_vel_command(commands):
    if base_vel_cmd_input is None:
        raise RuntimeError("base_vel_cmd_input has not been initialized")
    if commands.shape != base_vel_cmd_input.shape:
        raise ValueError(
            "Velocity command shape mismatch: "
            f"expected {tuple(base_vel_cmd_input.shape)}, got {tuple(commands.shape)}"
        )
    base_vel_cmd_input.copy_(
        commands.detach().to(
            device=base_vel_cmd_input.device,
            dtype=base_vel_cmd_input.dtype,
        )
    )


def base_vel_cmd(env: ManagerBasedEnv) -> torch.Tensor:
    if base_vel_cmd_input is None:
        raise RuntimeError("base_vel_cmd_input has not been initialized")
    return base_vel_cmd_input.clone().to(env.device)


def get_rsl_rough_policy(cfg, policy_device=None):
    env = gym.make("Isaac-Velocity-Rough-Unitree-Go2-v0", cfg=cfg)
    env = RslRlVecEnvWrapper(env)
    agent_cfg: RslRlOnPolicyRunnerCfg = copy.deepcopy(unitree_go2_rough_cfg)
    if policy_device is not None:
        agent_cfg["device"] = policy_device
    ckpt_path = get_checkpoint_path(
        log_path=CKPTS_DIR,
        run_dir=agent_cfg["load_run"],
        checkpoint=agent_cfg["load_checkpoint"],
    )
    ppo_runner = _make_inference_runner(env, agent_cfg)
    ppo_runner.load(ckpt_path)
    policy = ppo_runner.get_inference_policy(device=agent_cfg["device"])
    return env, policy
