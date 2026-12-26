import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase, TensorDictSequential, TensorDictModule
from torchrl.modules import ProbabilisticActor

from train.utils import (
    ValueNorm,
    IndependentBeta,
    BetaActor,
    GAE,
    make_sequence_batch,
    make_mlp,
)
from train.async_rgb_event_fusion import ObservationHistory, WindowRgbEventPerception


_PERCEPTION_METADATA_FIELDS = (
    "fusion_contract",
    "event_backend",
    "event_capture_transport",
    "event_processor_class",
    "event_temporal_mode",
    "event_upstream_repository",
    "event_upstream_commit",
    "event_config",
    "rgb_geometry",
    "event_camera_geometry",
    "rgb_camera_geometry",
)


def _canonicalize_perception_value(value, path=()):
    """Normalize metadata for checkpoint comparison."""
    if isinstance(value, Mapping):
        return {
            str(key): _canonicalize_perception_value(item, path + (str(key),))
            for key, item in value.items()
            if path + (str(key),) != ("event_config", "noise", "seed")
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(
            _canonicalize_perception_value(item, path + (str(index),))
            for index, item in enumerate(value)
        )
    return value


def _perception_contract(metadata, source_name: str):
    if not isinstance(metadata, Mapping):
        raise RuntimeError(
            f"{source_name} perception metadata must be a mapping, found {type(metadata).__name__}."
        )

    missing = [
        field
        for field in _PERCEPTION_METADATA_FIELDS
        if field not in metadata or metadata[field] is None
    ]
    if missing:
        raise RuntimeError(
            f"{source_name} perception contract is missing required metadata "
            f"field(s): {', '.join(missing)}."
        )

    mapping_fields = (
        "event_config",
        "rgb_geometry",
        "event_camera_geometry",
        "rgb_camera_geometry",
    )
    invalid_mappings = [
        field
        for field in mapping_fields
        if not isinstance(metadata[field], Mapping) or not metadata[field]
    ]
    if invalid_mappings:
        raise RuntimeError(
            f"{source_name} perception contract requires non-empty mapping "
            f"field(s): {', '.join(invalid_mappings)}."
        )

    return {
        field: _canonicalize_perception_value(metadata[field], (field,))
        for field in _PERCEPTION_METADATA_FIELDS
    }


def _perception_contract_differences(expected, saved, path=""):
    differences = []
    if isinstance(expected, Mapping) and isinstance(saved, Mapping):
        for key in sorted(set(expected) | set(saved)):
            key_path = f"{path}.{key}" if path else str(key)
            if key not in expected:
                differences.append(f"{key_path}: unexpected checkpoint field")
            elif key not in saved:
                differences.append(f"{key_path}: missing from checkpoint")
            else:
                differences.extend(
                    _perception_contract_differences(expected[key], saved[key], key_path)
                )
        return differences

    if isinstance(expected, tuple) and isinstance(saved, tuple):
        if len(expected) != len(saved):
            return [f"{path}: expected length {len(expected)}, checkpoint length {len(saved)}"]
        for index, (expected_item, saved_item) in enumerate(zip(expected, saved)):
            differences.extend(
                _perception_contract_differences(
                    expected_item,
                    saved_item,
                    f"{path}[{index}]",
                )
            )
        return differences

    numeric_pair = (
        isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and isinstance(saved, (int, float))
        and not isinstance(saved, bool)
    )
    if numeric_pair and float(expected) == float(saved):
        return differences

    if type(expected) is not type(saved) or expected != saved:
        differences.append(f"{path}: expected {expected!r}, checkpoint has {saved!r}")
    return differences


def _validate_checkpoint_perception_contract(
    expected_metadata,
    saved_metadata,
) -> None:
    """Reject checkpoints produced by a different RGB/Event pipeline."""
    expected = _perception_contract(expected_metadata, "Current runtime")
    saved = _perception_contract(saved_metadata, "Checkpoint")
    differences = _perception_contract_differences(expected, saved)
    if differences:
        displayed = differences[:8]
        if len(differences) > len(displayed):
            displayed.append(f"... and {len(differences) - len(displayed)} more difference(s)")
        raise RuntimeError(
            "Checkpoint perception contract mismatch; RGB/Event observations "
            "would not match the training pipeline:\n  - "
            + "\n  - ".join(displayed)
            + (
                "\nStart a new training run; do not resume perception weights "
                "under a different capture or preprocessing contract."
            )
        )


def _validate_exact_resume_metadata(expected_metadata, saved_metadata) -> None:
    """Require reward, batch, optimizer, stage, and rank contracts to match."""
    expected_contract = {
        "training_stage": expected_metadata.get("training_stage"),
        "dynamic_prediction": expected_metadata.get("dynamic_prediction"),
        "temporal_training": expected_metadata.get("temporal_training"),
        "ppo_training": expected_metadata.get("ppo_training"),
        "optimizer_schedule": expected_metadata.get("optimizer_schedule"),
        "checkpoint_progress": expected_metadata.get("checkpoint_progress"),
        "distributed": {
            key: expected_metadata.get("distributed", {}).get(key)
            for key in ("world_size", "envs_per_rank")
        },
    }
    saved_contract = {
        "training_stage": saved_metadata.get("training_stage"),
        "dynamic_prediction": saved_metadata.get("dynamic_prediction"),
        "temporal_training": saved_metadata.get("temporal_training"),
        "ppo_training": saved_metadata.get("ppo_training"),
        "optimizer_schedule": saved_metadata.get("optimizer_schedule"),
        "checkpoint_progress": saved_metadata.get("checkpoint_progress"),
        "distributed": {
            key: saved_metadata.get("distributed", {}).get(key)
            for key in ("world_size", "envs_per_rank")
        },
    }
    missing = [
        section
        for section, value in saved_contract.items()
        if value is None
        or (isinstance(value, Mapping) and any(item is None for item in value.values()))
    ]
    if missing:
        raise RuntimeError(
            "Exact-resume checkpoint metadata is incomplete; missing: " + ", ".join(missing)
        )
    differences = _perception_contract_differences(
        expected_contract,
        saved_contract,
    )
    if differences:
        raise RuntimeError(
            "Exact-resume training contract mismatch:\n  - " + "\n  - ".join(differences[:8])
        )


class PPO(TensorDictModuleBase):
    def __init__(self, cfg, observation_spec, action_spec, device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.runtime_metadata = {}

        rgb_channels = int(observation_spec["agents", "observation", "rgb_obs"].shape[-3])
        event_channels = int(observation_spec["agents", "observation", "event_obs"].shape[-3])
        feature_cfg = cfg.feature_extractor
        self.event_encoder_batch_size = int(feature_cfg.event_encoder_batch_size)
        if self.event_encoder_batch_size <= 0:
            raise ValueError("event_encoder_batch_size must be positive")
        temporal_cfg = feature_cfg.temporal_fusion
        self.window_steps = int(temporal_cfg.window_steps)
        self.dense_steps = temporal_cfg.dense_steps
        self.sparse_stride_steps = temporal_cfg.sparse_stride_steps
        if type(self.dense_steps) is not int or not 1 <= self.dense_steps <= self.window_steps:
            raise ValueError("dense_steps must be an integer in [1, window_steps]")
        if type(self.sparse_stride_steps) is not int or self.sparse_stride_steps <= 0:
            raise ValueError("sparse_stride_steps must be a positive integer")
        self.temporal_dim = int(temporal_cfg.dim)
        self.replay_contract = "raw_observation_windows_v1"
        self.fusion_contract = (
            f"rgb_event_decision_window{self.window_steps}_dim{self.temporal_dim}"
            f"_heads{int(temporal_cfg.heads)}_layers{int(temporal_cfg.layers)}"
            f"_dense{self.dense_steps}_stride{self.sparse_stride_steps}_anchored_v2"
        )
        print(f"[PPO] {self.fusion_contract}; replay={self.replay_contract}")
        self._optimizer_microbatch_size = int(cfg.optimizer_microbatch_size)
        if self._optimizer_microbatch_size <= 0:
            raise ValueError("optimizer_microbatch_size must be positive")
        perception_backbone = WindowRgbEventPerception(
            state_dim=int(observation_spec["agents", "observation", "state"].shape[-1]),
            rgb_channels=rgb_channels,
            event_channels=event_channels,
            window_steps=self.window_steps,
            dim=self.temporal_dim,
            heads=int(temporal_cfg.heads),
            layers=int(temporal_cfg.layers),
            rgb_pretrained=bool(feature_cfg.get("rgb_pretrained", False)),
            rgb_pretrained_path=feature_cfg.get("rgb_pretrained_path", None),
        )
        perception_in_keys = [
            "_history_rgb_ids",
            "_history_rgb_ages",
            "_history_event_ids",
            "_history_event_ages",
            ("agents", "observation", "state"),
        ]
        perception_out_keys = ["_perception_feature"]

        policy_trunk = make_mlp([256, 256])
        self.feature_extractor = TensorDictSequential(
            TensorDictModule(
                perception_backbone,
                in_keys=perception_in_keys,
                out_keys=perception_out_keys,
            ),
            TensorDictModule(policy_trunk, ["_perception_feature"], ["_feature"]),
        ).to(self.device)

        action_leaf_spec = action_spec["agents", "action"]
        self.action_dim = action_leaf_spec.shape[-1]

        self.actor = ProbabilisticActor(
            TensorDictModule(BetaActor(self.action_dim), ["_feature"], ["alpha", "beta"]),
            in_keys=["alpha", "beta"],
            out_keys=[("agents", "action_normalized")],
            distribution_class=IndependentBeta,
            return_log_prob=True,
        ).to(self.device)

        self.critic = TensorDictModule(nn.LazyLinear(1), ["_feature"], ["state_value"]).to(
            self.device
        )
        self.value_norm = ValueNorm(1).to(self.device)

        self.gae = GAE(0.99, 0.95)
        self.critic_loss_fn = nn.HuberLoss(delta=10, reduction="none")

        rgb_parameters = list(perception_backbone.rgb_encoder.features.parameters())
        rgb_ids = {id(parameter) for parameter in rgb_parameters}
        self.feature_extractor_optim = torch.optim.Adam(
            [
                {
                    "params": rgb_parameters,
                    "lr": float(feature_cfg.rgb_learning_rate),
                    "base_lr": float(feature_cfg.rgb_learning_rate),
                },
                {
                    "params": [
                        p for p in self.feature_extractor.parameters() if id(p) not in rgb_ids
                    ],
                    "lr": float(feature_cfg.learning_rate),
                    "base_lr": float(feature_cfg.learning_rate),
                },
            ]
        )
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor.learning_rate)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic.learning_rate)

        self.fe_scheduler = self._build_lr_scheduler(self.feature_extractor_optim)
        self.actor_scheduler = self._build_lr_scheduler(self.actor_optim)
        self.critic_scheduler = self._build_lr_scheduler(self.critic_optim)

        with torch.no_grad():
            dummy_input = observation_spec.zero()[:1].to(self.device)
            history = ObservationHistory(self, 1, self.device)
            self(history.attach(dummy_input))
        self.set_history(None)
        del dummy_input, history
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        def init_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.0)

        self.actor.apply(init_)
        self.critic.apply(init_)

    def set_history(self, history):
        self.feature_extractor[0].module.history = history

    def _lr_schedule_params(self):
        total_steps = max(int(getattr(self.cfg, "cosine_total_steps", 5000)), 1)
        warmup_steps = max(int(getattr(self.cfg, "warmup_steps", 0)), 0)
        if total_steps <= 1:
            warmup_steps = 0
        else:
            warmup_steps = min(warmup_steps, total_steps - 1)

        warmup_start = float(getattr(self.cfg, "warmup_start_factor", 1.0))
        warmup_start = min(max(warmup_start, 0.0), 1.0)
        min_lr_factor = float(getattr(self.cfg, "min_lr_factor", 0.0))
        min_lr_factor = min(max(min_lr_factor, 0.0), 1.0)

        return total_steps, warmup_steps, warmup_start, min_lr_factor

    def _build_lr_scheduler(self, optimizer):
        total_steps, warmup_steps, warmup_start, min_lr_factor = self._lr_schedule_params()
        decay_steps = max(total_steps - warmup_steps, 1)

        def lr_lambda(step):
            step = min(max(int(step), 0), total_steps)
            if warmup_steps > 0 and step < warmup_steps:
                progress = step / float(warmup_steps)
                return warmup_start + progress * (1.0 - warmup_start)

            progress = (step - warmup_steps) / float(decay_steps)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_factor + (1.0 - min_lr_factor) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    def forward(self, tensordict, operation: str = "policy"):
        if operation == "flat_loss":
            return self._flat_loss(tensordict)
        if operation != "policy":
            raise ValueError(f"Unsupported PPO forward operation: {operation!r}")

        self.feature_extractor(tensordict)
        self.actor(tensordict)
        self.critic(tensordict)

        action_normalized = tensordict["agents", "action_normalized"]
        actions = (
            2 * action_normalized * self.cfg.actor.action_limit
        ) - self.cfg.actor.action_limit
        tensordict["agents", "action"] = actions

        return tensordict

    def train_step(self, tensordict, distributed=None, ddp_model=None):
        history = self.feature_extractor[0].module.history
        with history.replay(tensordict):
            return self._train_step(tensordict, distributed, ddp_model)

    def _train_step(self, tensordict, distributed=None, ddp_model=None):
        rewards = tensordict["next", "agents", "reward"]
        terminated = tensordict["next", "terminated"]
        done = tensordict["next", "done"]
        # Recover unnormalized values before updating the running statistics.
        old_value_raw = self.value_norm.denormalize(tensordict["state_value"])
        next_value_raw = self.value_norm.denormalize(tensordict["next_state_value"])
        adv, return_raw = self.gae(
            rewards,
            terminated,
            done,
            old_value_raw,
            next_value_raw,
        )
        if distributed is None:
            adv_mean = adv.mean()
            adv_std = adv.std()
        else:
            adv_mean, adv_std = distributed.mean_std(adv)
        adv = (adv - adv_mean) / adv_std.clip(1e-7)
        self.value_norm.update(return_raw, distributed=distributed)
        ret = self.value_norm.normalize(return_raw)
        old_value_normalized = self.value_norm.normalize(old_value_raw)
        tensordict.set("adv", adv)
        tensordict.set("ret", ret)
        tensordict.set("old_value_normalized", old_value_normalized)

        infos = []
        for _ in range(self.cfg.training_epoch_num):
            logical_batches = make_sequence_batch(tensordict, self.cfg.num_minibatches)
            for _ in range(self.cfg.num_minibatches):
                logical_batch = next(logical_batches).reshape(-1)
                infos.append(
                    self._update_flat_batch(
                        logical_batch,
                        ddp_model=ddp_model,
                    )
                )
        infos = torch.stack(infos).to_tensordict()

        # Cached features become stale after the encoder update.
        self.feature_extractor[0].module.history.clear_features()

        # Advance the schedule once per rollout.
        self.fe_scheduler.step()
        self.actor_scheduler.step()
        self.critic_scheduler.step()

        infos = infos.apply(torch.mean, batch_size=[])
        return {k: v.item() for k, v in infos.items()}

    def _zero_optimizers(self):
        self.feature_extractor_optim.zero_grad(set_to_none=True)
        self.actor_optim.zero_grad(set_to_none=True)
        self.critic_optim.zero_grad(set_to_none=True)

    def _update_flat_batch(self, tensordict, ddp_model=None):
        """Update transitions using their indexed raw observation windows."""
        if len(tensordict.batch_size) != 1:
            raise ValueError(
                f"Expected flat transition batch [B], got {tuple(tensordict.batch_size)}"
            )
        return self._update_logical_batch(
            tensordict,
            microbatch_size=self._optimizer_microbatch_size,
            operation="flat_loss",
            local_loss=self._flat_loss,
            ddp_model=ddp_model,
        )

    def _update_logical_batch(
        self,
        tensordict,
        *,
        microbatch_size: int,
        operation: str,
        local_loss,
        ddp_model=None,
    ):
        """Accumulate one logical minibatch and take exactly one optimizer step."""
        logical_items = tensordict.batch_size[0]
        self._zero_optimizers()
        weighted_metrics = []

        starts = list(range(0, logical_items, microbatch_size))
        for microbatch_index, start in enumerate(starts):
            stop = min(start + microbatch_size, logical_items)
            microbatch = tensordict[start:stop]
            weight = float(stop - start) / float(logical_items)
            synchronize = microbatch_index == len(starts) - 1
            sync_context = (
                nullcontext() if ddp_model is None or synchronize else ddp_model.no_sync()
            )
            with sync_context:
                if ddp_model is None:
                    loss, metrics = local_loss(microbatch)
                else:
                    loss, metrics = ddp_model(
                        microbatch,
                        operation=operation,
                    )
                (loss * weight).backward()
            weighted_metrics.append((weight, metrics))

        feature_grad_norm = nn.utils.clip_grad.clip_grad_norm_(
            self.feature_extractor.parameters(), max_norm=1.0
        )
        actor_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.actor.parameters(), max_norm=5.0)
        critic_grad_norm = nn.utils.clip_grad.clip_grad_norm_(
            self.critic.parameters(), max_norm=5.0
        )
        self.feature_extractor_optim.step()
        self.actor_optim.step()
        self.critic_optim.step()

        reduced = {}
        for weight, metrics in weighted_metrics:
            for key, value in metrics.items():
                reduced[key] = reduced.get(key, 0.0) + value.detach() * weight
        reduced.update(
            {
                "actor_grad_norm": actor_grad_norm,
                "critic_grad_norm": critic_grad_norm,
                "feature_grad_norm": feature_grad_norm,
            }
        )
        return TensorDict(reduced, [])

    def _ppo_loss(self, tensordict, log_probs, entropies, value):
        """Compute the clipped PPO objective for shuffled transitions."""
        old_log_prob = tensordict["sample_log_prob"]
        log_ratio = (log_probs - old_log_prob).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio).unsqueeze(-1)
        advantage = tensordict["adv"]
        surr1 = advantage * ratio
        surr2 = advantage * ratio.clamp(
            1.0 - self.cfg.actor.clip_ratio,
            1.0 + self.cfg.actor.clip_ratio,
        )
        actor_loss = -torch.min(surr1, surr2).mean()
        entropy_raw = entropies.mean()
        entropy_loss = -self.cfg.entropy_loss_coefficient * entropy_raw

        old_value = tensordict["old_value_normalized"]
        ret = tensordict["ret"]
        value_clipped = old_value + (value - old_value).clamp(
            -self.cfg.critic.clip_ratio,
            self.cfg.critic.clip_ratio,
        )
        critic_loss = torch.maximum(
            self.critic_loss_fn(ret, value),
            self.critic_loss_fn(ret, value_clipped),
        ).mean()
        total_loss = actor_loss + critic_loss + entropy_loss

        approx_kl = ((ratio - 1.0) - log_ratio.unsqueeze(-1)).mean()
        explained_var = 1.0 - F.mse_loss(value.detach(), ret) / ret.var().clamp(min=1e-6)
        metrics = {
            "actor_loss": actor_loss,
            "critic_loss": critic_loss,
            "policy/entropy_raw": entropy_raw,
            "loss/entropy_term": entropy_loss,
            "approx_kl": approx_kl,
            "explained_var": explained_var,
        }
        return total_loss, metrics

    def _flat_loss(self, tensordict):
        """Re-encode historical observations with the current parameters."""
        if len(tensordict.batch_size) != 1:
            raise ValueError(
                f"Expected flat transition batch [B], got {tuple(tensordict.batch_size)}"
            )

        step_td = tensordict
        self.feature_extractor(step_td)

        distribution = self.actor.get_dist(step_td)
        action = step_td["agents", "action_normalized"].clamp(
            1e-6,
            1.0 - 1e-6,
        )
        log_probs = distribution.log_prob(action)
        entropies = distribution.entropy()
        value = self.critic(step_td)["state_value"]
        return self._ppo_loss(
            tensordict,
            log_probs,
            entropies,
            value,
        )

    def state_dict(self):
        return {
            "architecture_version": 5,
            "runtime_metadata": self.runtime_metadata,
            "feature_extractor": self.feature_extractor.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "value_norm": self.value_norm.state_dict(),
            "feature_extractor_optim": self.feature_extractor_optim.state_dict(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "fe_scheduler": self.fe_scheduler.state_dict(),
            "actor_scheduler": self.actor_scheduler.state_dict(),
            "critic_scheduler": self.critic_scheduler.state_dict(),
        }

    def load_state_dict(self, state_dict, load_optimizer: bool = True) -> bool:
        version = int(state_dict.get("architecture_version", 1))
        if version != 5:
            raise RuntimeError(
                "Checkpoint architecture is incompatible with window-Transformer PPO "
                f"(expected version 5, found {version}). Start a new formal training run."
            )

        saved_metadata = state_dict.get("runtime_metadata", {})
        expected_schema = self.runtime_metadata.get("event_schema_version")
        saved_schema = saved_metadata.get("event_schema_version")
        if expected_schema is None:
            raise RuntimeError(
                "Current runtime perception contract is missing event_schema_version."
            )
        if saved_schema is None:
            raise RuntimeError("Checkpoint perception contract is missing event_schema_version.")
        if saved_schema != expected_schema:
            raise RuntimeError(
                "Checkpoint Event schema mismatch: "
                f"expected {expected_schema}, found {saved_schema}."
            )

        _validate_checkpoint_perception_contract(
            self.runtime_metadata,
            saved_metadata,
        )
        if load_optimizer:
            _validate_exact_resume_metadata(
                self.runtime_metadata,
                saved_metadata,
            )

        self.feature_extractor.load_state_dict(state_dict["feature_extractor"])
        print("[PPO] feature_extractor loaded from checkpoint.")

        self.actor.load_state_dict(state_dict["actor"])
        print("[PPO] actor loaded from checkpoint.")

        self.critic.load_state_dict(state_dict["critic"])
        print("[PPO] critic loaded from checkpoint.")

        self.value_norm.load_state_dict(state_dict["value_norm"])
        print("[PPO] value_norm loaded from checkpoint.")
        history = self.feature_extractor[0].module.history
        if history is not None:
            history.clear_features()

        optimizer_keys = (
            "feature_extractor_optim",
            "actor_optim",
            "critic_optim",
        )
        if not load_optimizer:
            print("[PPO] optimizer states skipped; using fresh optimizers/schedulers.")
            return False

        scheduler_keys = (
            "fe_scheduler",
            "actor_scheduler",
            "critic_scheduler",
        )
        missing_training_state = [
            key for key in optimizer_keys + scheduler_keys if key not in state_dict
        ]
        if missing_training_state:
            raise RuntimeError(
                "checkpoint_load_optimizer=true requires a complete exact-resume "
                "training state; missing: " + ", ".join(missing_training_state)
            )

        self.feature_extractor_optim.load_state_dict(state_dict["feature_extractor_optim"])
        self.actor_optim.load_state_dict(state_dict["actor_optim"])
        self.critic_optim.load_state_dict(state_dict["critic_optim"])
        self.fe_scheduler.load_state_dict(state_dict["fe_scheduler"])
        self.actor_scheduler.load_state_dict(state_dict["actor_scheduler"])
        self.critic_scheduler.load_state_dict(state_dict["critic_scheduler"])
        print("[PPO] optimizer and scheduler states loaded for exact resume.")
        return True
