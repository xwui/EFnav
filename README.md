# EFnav

EFnav learns a navigation policy for the Unitree Go2 from asynchronous RGB and event observations. This repository contains the training pipeline and simulation evaluation.

## Installation

### Environment

Run all commands from the repository root on Linux. Use an NVIDIA RTX machine with a working Isaac Sim 4.5 and Isaac Lab environment. Enable the Isaac Lab assets, tasks and RSL-RL integration.

### Python dependencies

Use the PyTorch and torchvision versions compatible with your Isaac Lab installation. Install the following packages in the same Python environment, using your environment's version constraints.

```bash
python -m pip install torchrl tensordict gymnasium numpy hydra-core omegaconf pyyaml wandb
```

The RGB encoder loads torchvision's pretrained MobileNetV3-Small weights on first use. Cache the weights in advance for offline training.

### EVIS event camera plugin

Install the EVIS plugin from the revision in `third_party/evis.lock.yaml` in the same Python environment. If that exact editable installation already exists, reuse it. Training verifies the Git revision and checks tracked files for local edits.

```bash
git clone https://github.com/spikelab-jhu/isaac-sim-event-camera-plugin.git third_party/isaac-sim-event-camera-plugin
git -C third_party/isaac-sim-event-camera-plugin checkout --detach 7b53a02bc368267039f6a74f969eb6e72d4eadc0
python -m pip install -e ./third_party/isaac-sim-event-camera-plugin --no-deps
```

### Locomotion checkpoint

Supply the frozen Go2 rough-terrain locomotion checkpoint at `ckpts/unitree_go2/rough_model_7850.pt`. The source archive excludes model weights. The reference file has SHA-256 `d435f46dcf2d614cad28e21e033b34d6036d079924e1746530a36f2fba2315bd`. No trained navigation checkpoint is required to start stage 0.

## Training

Log in to Weights & Biases (W&B) for experiment tracking.

```bash
wandb login
```

Set these variables in your training shell to reduce CPU thread contention during distributed training and make CUDA enumerate GPUs in PCI bus order.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
```

### Single GPU

This example assumes CUDA device 0 corresponds to Vulkan device 0 in the Kit GPU table.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY CUDA_VISIBLE_DEVICES=0 \
  python -u run_curriculum.py --nproc-per-node 1 --vulkan-gpu-ids 0 \
  --start-stage 0 --headless --kit_args=--no-window
```

### Multiple GPUs

Launch one process per GPU. Each process simulates 128 robots by default. The example below uses two GPUs and assumes matching CUDA and Vulkan IDs. Check Kit's `[gpu.foundation]` table and list the Vulkan IDs in the same physical GPU order as `CUDA_VISIBLE_DEVICES`.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY CUDA_VISIBLE_DEVICES=0,1 \
  python -u run_curriculum.py --nproc-per-node 2 --vulkan-gpu-ids 0,1 \
  --start-stage 0 --headless --kit_args=--no-window
```

### Curriculum configuration

The default curriculum in [train.yaml](train/cfg/train.yaml) spans stages 0 through 10. Each stage specifies a goal-reaching threshold (`promote_reach_goal`). The final stage contains 30 static and 40 dynamic obstacles, with dynamic obstacle speeds of 1.10-1.25 m/s. Use the original run configuration when comparing historical scores.

| File | Settings |
| --- | --- |
| [train.yaml](train/cfg/train.yaml) | Curriculum, 14 reward coefficients, floor randomization and evaluation interval |
| [ppo.yaml](train/cfg/ppo.yaml) | PPO and the four-layer, 128-dimensional Transformer |
| [go2.yaml](train/cfg/go2.yaml) and [sim.yaml](train/cfg/sim.yaml) | Robot, cameras and simulator. RGB images update at 10 Hz and event observations at 50 Hz. |

Append `env.floor_randomization.enabled=false` to a training command to disable floor patterns while retaining base color sampling. To disable only local illumination variations on the floor, append `env.floor_randomization.local_illumination.enabled=false`. RGB brightness augmentation is configured separately.

## Evaluation

Training evaluates the policy in simulation every 1,000 PPO iterations by default. Set `eval_interval` in [train.yaml](train/cfg/train.yaml) to change the frequency. This release includes evaluation during training only.

Rank 0 aggregates results across workers, weighted by environment count, and appends one record per evaluation to `evaluations.jsonl` in the checkpoint directory. By default, this is the W&B run's files directory. Each record includes the run ID, iteration, evaluated curriculum stage, environment count and metrics.

| Metric key | Meaning |
| --- | --- |
| `eval/stats.reach_goal` | Fraction of episodes that reached the goal |
| `eval/stats.collision` | Fraction of episodes that ended in collision |
| `eval/stats.return` | Mean episode return |
| `eval/stats.episode_len` | Mean episode length in steps |

The runner saves checkpoints at stage promotion, curriculum completion or the end of the training budget. It records checkpoint paths and stage handoff metadata under `curriculum_runs/<run_id>/`. Evaluations between these milestones do not trigger periodic checkpoint saves.

## Citation

The paper citation and BibTeX entry are pending.

## License

A license for the EFnav source code has not yet been specified.
