import argparse
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN_SCRIPT = REPO_ROOT / "train" / "train.py"
DEFAULT_TRAIN_CFG = REPO_ROOT / "train" / "cfg" / "train.yaml"


def _load_total_stages(config_path: Path) -> int:
    try:
        import yaml
    except ImportError:
        try:
            from omegaconf import OmegaConf
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML or OmegaConf is required to read curriculum stages from train.yaml"
            ) from exc
        cfg = OmegaConf.to_container(OmegaConf.load(str(config_path)), resolve=False)
    else:
        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    curriculum = cfg.get("curriculum") or {}
    stages = curriculum.get("stages") or []
    if not stages:
        raise RuntimeError(f"No curriculum stages found in {config_path}")
    return len(stages)


def _as_hydra_path(path_value: str) -> str:
    return Path(path_value).resolve().as_posix()


def _as_hydra_string(value: str) -> str:
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _resolve_from_repo(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


def _quote_cmd(cmd) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def _resolve_train_config_name(train_script: Path, train_config: Path) -> str:
    """Resolve the Hydra config name relative to the training script."""
    if not train_script.is_file():
        raise FileNotFoundError(f"Training script does not exist: {train_script}")
    if not train_config.is_file():
        raise FileNotFoundError(f"Training config does not exist: {train_config}")
    if train_config.suffix != ".yaml":
        raise ValueError(f"Training config must be a .yaml file, got: {train_config}")

    expected_cfg_dir = (train_script.parent / "cfg").resolve()
    if train_config.parent.resolve() != expected_cfg_dir:
        raise ValueError(
            "--train-config must be located in the cfg directory used by "
            f"train.py ({expected_cfg_dir}); got {train_config}."
        )
    return train_config.stem


def _reject_conflicting_config_passthrough(passthrough_args) -> None:
    """Prevent an unknown Hydra argument from overriding --train-config."""
    for argument in passthrough_args:
        clean = str(argument).lstrip("+")
        if clean in {"--config-name", "--config-dir"} or clean.startswith(
            ("--config-name=", "--config-dir=", "config_name=")
        ):
            raise ValueError(
                "Do not pass Hydra config selection arguments after the runner "
                "options; use --train-config so stage counting and training use "
                "the same file."
            )


def _metadata_signature(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot_stage_metadata(state_dir: Path, run_id: str, stage: int):
    run_state_dir = state_dir / run_id
    if not run_state_dir.exists():
        return {}

    return {
        path.resolve(): _metadata_signature(path)
        for path in run_state_dir.glob(f"curriculum_meta_stage{stage}_*.json")
        if path.is_file()
    }


def _find_fresh_stage_metadata(
    state_dir: Path,
    run_id: str,
    stage: int,
    prior_signatures,
):
    """Find the single metadata file created or rewritten by this stage run."""
    run_state_dir = state_dir / run_id
    if not run_state_dir.exists():
        return None

    candidates = []
    for path in run_state_dir.glob(f"curriculum_meta_stage{stage}_*.json"):
        if not path.is_file():
            continue
        resolved_path = path.resolve()
        signature = _metadata_signature(path)
        if prior_signatures.get(resolved_path) != signature:
            candidates.append(resolved_path)

    if not candidates:
        return None
    if len(candidates) != 1:
        formatted = ", ".join(str(path) for path in sorted(candidates))
        raise RuntimeError(
            "Expected exactly one fresh curriculum hand-off metadata file for "
            f"stage {stage}, found {len(candidates)}: {formatted}"
        )
    return candidates[0]


def _parse_created_at(value, metadata_path: Path) -> float:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"Missing created_at in {metadata_path}")
    try:
        created_at = datetime.datetime.fromisoformat(value)
    except ValueError as exc:
        raise RuntimeError(f"Invalid created_at={value!r} in {metadata_path}") from exc
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise RuntimeError(f"created_at must include a timezone in {metadata_path}: {value!r}")
    return created_at.timestamp()


def _metadata_int(metadata, field: str, metadata_path: Path) -> int:
    value = metadata.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"Invalid or missing integer {field} in {metadata_path}: {value!r}")
    return value


def _load_and_validate_promotion_metadata(
    metadata_path: Path,
    *,
    run_id: str,
    completed_stage: int,
    total_stages: int,
    expected_world_size: int,
    expected_frames_offset: int,
    started_at: float,
    finished_at: float,
    expect_final_completion: bool = False,
):
    """Load and strictly validate promotion or final-completion metadata."""
    try:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to read promotion metadata {metadata_path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise RuntimeError(f"Promotion metadata must contain an object: {metadata_path}")
    if metadata.get("metadata_schema_version") != 2:
        raise RuntimeError(
            "Unsupported promotion metadata schema: expected version 2, got "
            f"{metadata.get('metadata_schema_version')!r} in {metadata_path}"
        )

    if expect_final_completion:
        if completed_stage != total_stages - 1:
            raise RuntimeError(
                "Final completion metadata was requested for a non-final stage: "
                f"stage={completed_stage}, total_stages={total_stages}."
            )
        if (
            metadata.get("completed") is not True
            or metadata.get("promoted") is not False
            or metadata.get("completion_type") != "final_stage"
        ):
            raise RuntimeError(
                "Final completion metadata must declare completed=true, "
                "promoted=false, and completion_type='final_stage': "
                f"{metadata_path}"
            )
    elif metadata.get("promoted") is not True:
        raise RuntimeError(f"Promotion metadata does not declare promoted=true: {metadata_path}")
    if str(metadata.get("wandb_run_id")) != run_id:
        raise RuntimeError(
            "Promotion metadata run ID mismatch: expected "
            f"{run_id!r}, got {metadata.get('wandb_run_id')!r} in {metadata_path}"
        )

    metadata_completed_stage = _metadata_int(
        metadata,
        "completed_stage",
        metadata_path,
    )
    if metadata_completed_stage != completed_stage:
        raise RuntimeError(
            "Promotion metadata completed_stage mismatch: expected "
            f"{completed_stage}, got {metadata_completed_stage} in {metadata_path}"
        )
    if expect_final_completion:
        if metadata.get("next_stage") is not None:
            raise RuntimeError(
                f"Final completion metadata must have next_stage=null: {metadata_path}"
            )
        next_stage = None
        expected_name = f"curriculum_meta_stage{completed_stage}_complete.json"
    else:
        next_stage = _metadata_int(metadata, "next_stage", metadata_path)
        expected_next_stage = completed_stage + 1
        if next_stage != expected_next_stage or next_stage >= total_stages:
            raise RuntimeError(
                "Promotion metadata must advance exactly one valid stage: expected "
                f"next_stage={expected_next_stage}, got {next_stage} in {metadata_path}"
            )
        expected_name = f"curriculum_meta_stage{completed_stage}_to_{next_stage}.json"
    if metadata_path.name != expected_name:
        raise RuntimeError(
            f"Promotion metadata filename must be {expected_name}, got {metadata_path.name}"
        )

    created_timestamp = _parse_created_at(metadata.get("created_at"), metadata_path)
    if created_timestamp < started_at or created_timestamp > finished_at + 5.0:
        raise RuntimeError(
            "Promotion metadata is not fresh for this subprocess: "
            f"created_at={metadata.get('created_at')!r}, "
            f"stage_started_at={started_at}, stage_finished_at={finished_at}, "
            f"path={metadata_path}"
        )

    checkpoint_value = metadata.get("checkpoint_path")
    if not isinstance(checkpoint_value, str) or not checkpoint_value.strip():
        raise RuntimeError(f"Missing checkpoint_path in {metadata_path}")
    checkpoint_path = Path(checkpoint_value).expanduser()
    if not checkpoint_path.is_absolute():
        raise RuntimeError(
            f"checkpoint_path must be absolute in {metadata_path}: {checkpoint_value!r}"
        )
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise RuntimeError(
            f"Promotion checkpoint does not exist or is not a file: {checkpoint_path}"
        )

    integer_fields = {}
    for field in (
        "frames_per_rank",
        "frames_per_rank_offset",
        "global_env_frames",
        "training_iterations",
        "stage_training_iterations",
        "minibatch_updates",
        "stage_minibatch_updates",
        "world_size",
        "envs_per_rank",
        "training_frame_num",
        "training_epoch_num",
        "num_minibatches",
        "frames_per_batch_per_rank",
    ):
        integer_fields[field] = _metadata_int(metadata, field, metadata_path)

    metadata_world_size = integer_fields["world_size"]
    if metadata_world_size != expected_world_size:
        raise RuntimeError(
            "Promotion metadata world_size mismatch: expected "
            f"{expected_world_size}, got {metadata_world_size} in {metadata_path}"
        )
    if integer_fields["frames_per_rank_offset"] != expected_frames_offset:
        raise RuntimeError(
            "Promotion metadata frames_per_rank_offset mismatch: expected "
            f"{expected_frames_offset}, got "
            f"{integer_fields['frames_per_rank_offset']} in {metadata_path}"
        )
    frames_per_rank = integer_fields["frames_per_rank"]
    if frames_per_rank < expected_frames_offset:
        raise RuntimeError(
            "Promotion metadata frames_per_rank moved backwards: expected at "
            f"least {expected_frames_offset}, got {frames_per_rank} in "
            f"{metadata_path}"
        )
    expected_global_frames = frames_per_rank * metadata_world_size
    if integer_fields["global_env_frames"] != expected_global_frames:
        raise RuntimeError(
            "Promotion metadata global_env_frames is inconsistent: expected "
            f"{expected_global_frames}, got "
            f"{integer_fields['global_env_frames']} in {metadata_path}"
        )
    if integer_fields["training_iterations"] < 0:
        raise RuntimeError(f"training_iterations must be non-negative in {metadata_path}")
    if integer_fields["stage_training_iterations"] < 0:
        raise RuntimeError(f"stage_training_iterations must be non-negative in {metadata_path}")
    if integer_fields["stage_training_iterations"] > integer_fields["training_iterations"]:
        raise RuntimeError(
            f"stage_training_iterations cannot exceed training_iterations in {metadata_path}"
        )
    if integer_fields["envs_per_rank"] <= 0:
        raise RuntimeError(f"envs_per_rank must be positive in {metadata_path}")
    if integer_fields["training_frame_num"] <= 0:
        raise RuntimeError(f"training_frame_num must be positive in {metadata_path}")
    if integer_fields["training_epoch_num"] <= 0:
        raise RuntimeError(f"training_epoch_num must be positive in {metadata_path}")
    if integer_fields["num_minibatches"] <= 0:
        raise RuntimeError(f"num_minibatches must be positive in {metadata_path}")
    expected_frames_per_batch = (
        integer_fields["envs_per_rank"] * integer_fields["training_frame_num"]
    )
    frames_per_batch = integer_fields["frames_per_batch_per_rank"]
    if frames_per_batch != expected_frames_per_batch:
        raise RuntimeError(
            "Promotion metadata frames_per_batch_per_rank is inconsistent: "
            f"expected {expected_frames_per_batch}, got {frames_per_batch} in "
            f"{metadata_path}"
        )
    if integer_fields["frames_per_rank_offset"] % frames_per_batch != 0:
        raise RuntimeError(
            f"Promotion metadata frames_per_rank_offset is not rollout-aligned in {metadata_path}"
        )
    stage_frames = frames_per_rank - integer_fields["frames_per_rank_offset"]
    if stage_frames % frames_per_batch != 0:
        raise RuntimeError(
            f"Promotion metadata stage frame count is not rollout-aligned in {metadata_path}"
        )
    expected_stage_iterations = stage_frames // frames_per_batch
    if integer_fields["stage_training_iterations"] != expected_stage_iterations:
        raise RuntimeError(
            "Promotion metadata stage_training_iterations is inconsistent: "
            f"expected {expected_stage_iterations}, got "
            f"{integer_fields['stage_training_iterations']} in {metadata_path}"
        )
    expected_training_iterations = frames_per_rank // frames_per_batch
    if integer_fields["training_iterations"] != expected_training_iterations:
        raise RuntimeError(
            "Promotion metadata training_iterations is inconsistent: expected "
            f"{expected_training_iterations}, got "
            f"{integer_fields['training_iterations']} in {metadata_path}"
        )
    updates_per_iteration = integer_fields["training_epoch_num"] * integer_fields["num_minibatches"]
    expected_minibatch_updates = expected_training_iterations * updates_per_iteration
    if integer_fields["minibatch_updates"] != expected_minibatch_updates:
        raise RuntimeError(
            "Promotion metadata minibatch_updates is inconsistent: expected "
            f"{expected_minibatch_updates}, got "
            f"{integer_fields['minibatch_updates']} in {metadata_path}"
        )
    expected_stage_minibatch_updates = expected_stage_iterations * updates_per_iteration
    if integer_fields["stage_minibatch_updates"] != expected_stage_minibatch_updates:
        raise RuntimeError(
            "Promotion metadata stage_minibatch_updates is inconsistent: "
            f"expected {expected_stage_minibatch_updates}, got "
            f"{integer_fields['stage_minibatch_updates']} in {metadata_path}"
        )

    return metadata, checkpoint_path, next_stage, frames_per_rank


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run EFnav curriculum stages as sequential Isaac subprocesses."
    )
    parser.add_argument("--start-stage", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--total-stages",
        type=int,
        default=None,
        help=(
            "Optional assertion for the number of stages declared by "
            "--train-config; it does not truncate the curriculum."
        ),
    )
    parser.add_argument("--wandb-run-id", type=str, default=None)
    parser.add_argument(
        "--frames-per-rank-offset",
        "--global-frames-offset",
        dest="frames_per_rank_offset",
        type=int,
        default=0,
        help=(
            "Per-rank frame offset for a manually resumed first stage. "
            "--global-frames-offset is retained as a deprecated alias."
        ),
    )
    parser.add_argument(
        "--resume-world-size",
        type=int,
        default=None,
        help=(
            "World size that produced a manually supplied non-zero frame "
            "offset. Later curriculum stages obtain this from promotion metadata."
        ),
    )
    parser.add_argument("--state-dir", type=str, default="curriculum_runs")
    parser.add_argument("--train-script", type=str, default=str(DEFAULT_TRAIN_SCRIPT))
    parser.add_argument("--train-config", type=str, default=str(DEFAULT_TRAIN_CFG))
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument(
        "--gpu-binding-check",
        action="store_true",
        help=(
            "Start one Kit instance per rank with the requested GPU config "
            "and exit before environment creation."
        ),
    )
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default=None,
        help=(
            "Deprecated and rejected: configure CUDA_VISIBLE_DEVICES before "
            "launching this runner instead."
        ),
    )
    parser.add_argument(
        "--vulkan-gpu-ids",
        type=str,
        default=None,
        help=(
            "Comma-separated Device-IDs from Kit's [gpu.foundation] table, "
            "one per local torchrun rank. Required when "
            "CUDA_VISIBLE_DEVICES is set because CUDA does not remap Vulkan."
        ),
    )
    return parser.parse_known_args()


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


def _parse_cuda_visible_devices(value: str | None) -> list[str] | None:
    if value is None:
        return None
    devices = [part.strip() for part in value.split(",")]
    if not devices or any(not device for device in devices):
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must be a comma-separated list without "
            f"empty entries, got {value!r}."
        )
    if len(set(devices)) != len(devices):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must not contain duplicate GPU entries.")
    return devices


def _ensure_open_file_limit(minimum: int = 65535) -> tuple[int, int] | None:
    """Raise the inherited soft file-descriptor limit for multi-Kit startup."""
    if os.name == "nt":
        return None

    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    hard_is_infinite = hard == resource.RLIM_INFINITY
    if not hard_is_infinite and hard < minimum:
        raise RuntimeError(
            f"RLIMIT_NOFILE hard limit is {hard}, but multi-GPU Kit startup "
            f"requires at least {minimum}. Raise the hard limit before launch."
        )
    if soft < minimum:
        resource.setrlimit(resource.RLIMIT_NOFILE, (minimum, hard))
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < minimum:
        raise RuntimeError(f"Failed to raise RLIMIT_NOFILE soft limit to {minimum}; got {soft}.")
    return int(soft), int(hard)


def _find_live_train_processes(train_script: Path, run_id: str) -> list[tuple[int, str]]:
    """Return live processes executing this training script for the same run."""
    if os.name != "posix":
        return []

    expected_script = train_script.resolve()
    run_override = f"wandb.run_id={_as_hydra_string(run_id)}"
    matches = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    for process_dir in proc_root.iterdir():
        if not process_dir.name.isdigit():
            continue
        pid = int(process_dir.name)
        if pid == os.getpid():
            continue
        try:
            raw_cmdline = (process_dir / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        argv = [
            value.decode("utf-8", errors="replace") for value in raw_cmdline.split(b"\0") if value
        ]
        if run_override not in argv:
            continue
        executes_train_script = False
        for argument in argv[1:]:
            try:
                argument_path = Path(argument)
                if argument_path.is_absolute() and argument_path.resolve() == expected_script:
                    executes_train_script = True
                    break
            except (OSError, RuntimeError):
                continue
        if executes_train_script:
            matches.append((pid, " ".join(shlex.quote(value) for value in argv)))
    return matches


def main() -> int:
    args, passthrough_args = _parse_args()

    train_script = _resolve_from_repo(args.train_script)
    train_config = _resolve_from_repo(args.train_config)
    train_config_name = _resolve_train_config_name(train_script, train_config)
    _reject_conflicting_config_passthrough(passthrough_args)
    state_dir = _resolve_from_repo(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)

    configured_total_stages = _load_total_stages(train_config)
    if args.total_stages is not None and int(args.total_stages) != configured_total_stages:
        raise RuntimeError(
            f"--total-stages={args.total_stages} disagrees with "
            f"{train_config}, which defines {configured_total_stages} stages."
        )
    total_stages = configured_total_stages

    run_id = str(args.wandb_run_id) if args.wandb_run_id else f"run_{uuid.uuid4().hex[:12]}"
    checkpoint = None
    if args.checkpoint:
        initial_checkpoint = _resolve_from_repo(args.checkpoint)
        if not initial_checkpoint.is_file():
            raise FileNotFoundError(f"Initial checkpoint does not exist: {initial_checkpoint}")
        checkpoint = str(initial_checkpoint)
    frames_offset = int(args.frames_per_rank_offset)
    resume_world_size = args.resume_world_size
    if resume_world_size is not None:
        resume_world_size = int(resume_world_size)
    stage = int(args.start_stage)
    nproc_per_node = int(args.nproc_per_node)
    if args.gpu_ids is not None:
        raise RuntimeError(
            "--gpu-ids is no longer supported because it ambiguously mixed "
            "host, CUDA-logical, and Vulkan GPU numbering. Preserve the "
            "screen/session CUDA_VISIBLE_DEVICES value and pass the matching "
            "Kit [gpu.foundation] IDs with --vulkan-gpu-ids instead."
        )
    vulkan_gpu_ids = _parse_gpu_ids(
        args.vulkan_gpu_ids,
        "--vulkan-gpu-ids",
    )
    inherited_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    cuda_visible_devices = _parse_cuda_visible_devices(inherited_cuda_visible)
    inherited_cuda_order = os.environ.get("CUDA_DEVICE_ORDER")

    if stage < 0 or stage >= total_stages:
        raise RuntimeError(f"--start-stage={stage} is out of range for {total_stages} stages")
    if nproc_per_node <= 0:
        raise RuntimeError("--nproc-per-node must be positive")
    if frames_offset < 0:
        raise RuntimeError("--frames-per-rank-offset must be non-negative")
    if frames_offset > 0:
        if checkpoint is None:
            raise RuntimeError("A non-zero --frames-per-rank-offset requires --checkpoint.")
        if resume_world_size is None or resume_world_size <= 0:
            raise RuntimeError(
                "A non-zero --frames-per-rank-offset requires a positive --resume-world-size."
            )
        if resume_world_size != nproc_per_node:
            raise RuntimeError(
                "Changing world size while resuming is not supported: "
                f"checkpoint world_size={resume_world_size}, current "
                f"--nproc-per-node={nproc_per_node}."
            )
    elif resume_world_size is not None:
        raise RuntimeError(
            "--resume-world-size is only valid with a non-zero --frames-per-rank-offset."
        )
    if nproc_per_node > 1 and cuda_visible_devices is None:
        raise RuntimeError(
            "Multi-GPU training requires an explicit CUDA_VISIBLE_DEVICES "
            "list with exactly one entry per local worker. UUID entries are "
            "recommended so the runner cannot accidentally touch every host GPU."
        )
    if (
        cuda_visible_devices is not None
        and any(device.isdecimal() for device in cuda_visible_devices)
        and inherited_cuda_order != "PCI_BUS_ID"
    ):
        raise RuntimeError(
            "Numeric CUDA_VISIBLE_DEVICES entries are ambiguous unless "
            "CUDA_DEVICE_ORDER=PCI_BUS_ID was already set before launch. "
            "Prefer the GPU UUID list reported by nvidia-smi. Current values: "
            f"CUDA_VISIBLE_DEVICES={inherited_cuda_visible!r}, "
            f"CUDA_DEVICE_ORDER={inherited_cuda_order!r}."
        )
    if cuda_visible_devices is not None and len(cuda_visible_devices) != nproc_per_node:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must expose exactly one device per local "
            f"worker: found {len(cuda_visible_devices)} entries but "
            f"--nproc-per-node={nproc_per_node}. Current value: "
            f"{inherited_cuda_visible!r}."
        )
    if vulkan_gpu_ids is not None and len(vulkan_gpu_ids) != nproc_per_node:
        raise RuntimeError(
            f"--vulkan-gpu-ids contains {len(vulkan_gpu_ids)} devices, but "
            f"--nproc-per-node={nproc_per_node}."
        )
    if cuda_visible_devices is not None and vulkan_gpu_ids is None:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES is set, so --vulkan-gpu-ids is required. "
            "Use Device-IDs from Kit's [gpu.foundation] table, not CUDA or "
            "nvidia-smi logical indices."
        )
    if vulkan_gpu_ids is None:
        vulkan_gpu_ids = list(range(nproc_per_node))

    nofile_limits = _ensure_open_file_limit()

    child_env = os.environ.copy()

    print(f"[CurriculumRunner] wandb_run_id={run_id}")
    print(f"[CurriculumRunner] total_stages={total_stages}, start_stage={stage}")
    print(f"[CurriculumRunner] train_config={train_config}")
    print(f"[CurriculumRunner] state_dir={state_dir}")
    print(f"[CurriculumRunner] processes_per_node={nproc_per_node}")
    print(f"[CurriculumRunner] inherited CUDA_VISIBLE_DEVICES={inherited_cuda_visible!r}")
    print(f"[CurriculumRunner] inherited CUDA_DEVICE_ORDER={inherited_cuda_order!r}")
    print(f"[CurriculumRunner] vulkan_gpu_ids={vulkan_gpu_ids}")
    for local_rank in range(nproc_per_node):
        cuda_token = (
            cuda_visible_devices[local_rank]
            if cuda_visible_devices is not None
            else f"host-ordinal-{local_rank}"
        )
        print(
            f"[CurriculumRunner] rank {local_rank}: "
            f"CUDA logical {local_rank} -> {cuda_token!r}; "
            f"Vulkan foundation -> {vulkan_gpu_ids[local_rank]}"
        )
    if nofile_limits is not None:
        print(f"[CurriculumRunner] RLIMIT_NOFILE soft={nofile_limits[0]}, hard={nofile_limits[1]}")

    while stage < total_stages:
        live_train_processes = _find_live_train_processes(train_script, run_id)
        if live_train_processes:
            details = "\n".join(f"  PID {pid}: {command}" for pid, command in live_train_processes)
            raise RuntimeError(
                f"Refusing to start while train.py processes for run {run_id!r} "
                "are still alive. Stop them and confirm their GPU memory has "
                f"been released:\n{details}"
            )

        launcher = [sys.executable]
        launcher_args = []
        if nproc_per_node > 1:
            launcher.extend(
                [
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={nproc_per_node}",
                ]
            )
            launcher_args.append("--distributed")
        launcher_args.append(
            "--vulkan-gpu-ids=" + ",".join(str(gpu_id) for gpu_id in vulkan_gpu_ids)
        )
        if args.gpu_binding_check:
            launcher_args.append("--gpu-binding-check")

        cmd = [
            *launcher,
            str(train_script),
            *launcher_args,
            f"--config-name={train_config_name}",
            *passthrough_args,
            f"curriculum.start_stage={stage}",
            "curriculum.exit_on_promote=true",
            f"curriculum.state_dir={state_dir.as_posix()}",
            f"wandb.run_id={_as_hydra_string(run_id)}",
            f"frames_per_rank_offset={frames_offset}",
        ]
        if frames_offset > 0:
            cmd.append(f"resume_world_size={resume_world_size}")
        if checkpoint:
            cmd.append(f"checkpoint={_as_hydra_path(checkpoint)}")

        print("")
        print(f"[CurriculumRunner] Starting stage {stage}/{total_stages - 1}")
        print(f"[CurriculumRunner] Command: {_quote_cmd(cmd)}")
        prior_metadata = _snapshot_stage_metadata(state_dir, run_id, stage)
        started_at = time.time()
        result = subprocess.run(cmd, cwd=str(REPO_ROOT), env=child_env)
        finished_at = time.time()
        if args.gpu_binding_check:
            if result.returncode == 0:
                print(
                    "[CurriculumRunner] GPU launch/config smoke check "
                    "completed on all ranks. Confirm each Kit "
                    "[gpu.foundation] Bus-ID before formal training."
                )
            else:
                print(
                    "[CurriculumRunner] GPU binding check failed with exit code "
                    f"{result.returncode}."
                )
            return int(result.returncode)
        if result.returncode != 0:
            print(
                f"[CurriculumRunner] Stage {stage} failed with exit code "
                f"{result.returncode}. Any checkpoint or metadata written by "
                "the failed process is retained for diagnosis only."
            )
            return int(result.returncode)

        try:
            metadata_path = _find_fresh_stage_metadata(
                state_dir,
                run_id,
                stage,
                prior_metadata,
            )
        except RuntimeError as exc:
            print(f"[CurriculumRunner] Invalid promotion hand-off: {exc}")
            return 3

        if metadata_path is None:
            print(
                f"[CurriculumRunner] Stage {stage} exited without fresh hand-off metadata. "
                "It did not meet its configured Eval threshold; treating the "
                "curriculum run as failed."
            )
            return 2

        try:
            (
                metadata,
                checkpoint_path,
                next_stage,
                frames_offset,
            ) = _load_and_validate_promotion_metadata(
                metadata_path,
                run_id=run_id,
                completed_stage=stage,
                total_stages=total_stages,
                expected_world_size=nproc_per_node,
                expected_frames_offset=frames_offset,
                started_at=started_at,
                finished_at=finished_at,
                expect_final_completion=(stage == total_stages - 1),
            )
        except RuntimeError as exc:
            print(f"[CurriculumRunner] Invalid promotion hand-off: {exc}")
            return 3

        if stage == total_stages - 1:
            print(
                f"[CurriculumRunner] Final stage {stage} completion verified; "
                f"frames_per_rank={frames_offset}. All stages solved."
            )
            print(f"[CurriculumRunner] Final checkpoint: {checkpoint_path}")
            return 0

        checkpoint = str(checkpoint_path)
        resume_world_size = int(metadata["world_size"])
        print(
            f"[CurriculumRunner] Stage {stage} promoted to {next_stage}; "
            f"frames_per_rank_offset={frames_offset}, "
            f"resume_world_size={resume_world_size}"
        )
        print(f"[CurriculumRunner] Next checkpoint: {checkpoint}")
        stage = next_stage

    print("[CurriculumRunner] All stages complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
