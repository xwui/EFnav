from contextlib import contextmanager

import torch
import torch.nn as nn


class ObservationHistory:
    """Store fresh frames on CPU and index histories per environment."""

    def __init__(self, policy, num_envs: int, device):
        self.device = torch.device(device)
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.window_steps = policy.window_steps
        self.dense_steps = policy.dense_steps
        self.sparse_stride_steps = policy.sparse_stride_steps
        self.event_encoder_batch_size = policy.event_encoder_batch_size
        self.rgb_encoder_batch_size = policy.cfg.feature_extractor.rgb_encoder_batch_size
        if type(self.rgb_encoder_batch_size) is not int or self.rgb_encoder_batch_size <= 0:
            raise ValueError("rgb_encoder_batch_size must be a positive integer")
        self._replay_banks = {}
        self.lengths = {"rgb": self.window_steps // 5, "event": self.window_steps}
        old_steps = self.window_steps - self.dense_steps
        old_slots = (
            (old_steps + self.sparse_stride_steps - 1) // self.sparse_stride_steps + 1
            if old_steps
            else 0
        )
        self.selected_lengths = {
            name: min(self.lengths[name], (self.dense_steps + period - 1) // period + old_slots)
            for name, period in {"rgb": 5, "event": 1}.items()
        }
        self.steps = torch.full((num_envs, 1), -1, device=device, dtype=torch.long)
        self.anchor_offsets = (
            torch.arange(
                (self.window_steps + self.sparse_stride_steps - 1) // self.sparse_stride_steps + 1,
                device=device,
            )
            * self.sparse_stride_steps
        )
        self.frames = {name: {} for name in self.lengths}
        self.features = {name: {} for name in self.lengths}
        self.templates = {}
        self.next_id = 0
        self.indices = {
            name: torch.full((num_envs, size), -1, device=device, dtype=torch.long)
            for name, size in self.lengths.items()
        }
        self.ages = {name: torch.zeros_like(ids) for name, ids in self.indices.items()}
        policy.set_history(self)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.steps.fill_(-1)
        else:
            self.steps[env_ids] = -1
        for name in self.lengths:
            if env_ids is None:
                self.indices[name].fill_(-1)
                self.ages[name].zero_()
            else:
                self.indices[name][env_ids] = -1
                self.ages[name][env_ids] = 0

    def _select(self, name, ids, ages, steps):
        """Pack dense recent frames and representatives of completed time bins."""
        if self.dense_steps == self.window_steps:
            return ids, ages
        valid = ids >= 0
        capture_steps = steps - ages
        # Anchor sparse samples to the episode clock.
        anchors = (
            steps // self.sparse_stride_steps
        ) * self.sparse_stride_steps - self.anchor_offsets
        eligible = (
            valid[:, None, :]
            & (anchors[:, :, None] >= 0)
            & (capture_steps[:, None, :] <= anchors[:, :, None])
            & (capture_steps[:, None, :] > anchors[:, :, None] - self.sparse_stride_steps)
        )
        scores = ages[:, None, :].expand_as(eligible).masked_fill(~eligible, self.window_steps)
        best_age, best_index = scores.min(dim=-1)
        old = (best_age >= self.dense_steps) & (best_age < self.window_steps)
        selected = torch.zeros_like(ids)
        selected.scatter_add_(1, best_index, old.long())
        keep = (selected > 0) | (valid & (ages < self.dense_steps))
        # Keep the latest valid frame across observation gaps.
        newest = ages.masked_fill(~valid, self.window_steps).argmin(dim=1, keepdim=True)
        keep.scatter_(1, newest, valid.gather(1, newest))
        positions = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
        order = positions.masked_fill(~keep, ids.shape[1]).argsort(dim=1, stable=True)
        order = order[:, : self.selected_lengths[name]]
        packed_valid = keep.gather(1, order)
        return (
            ids.gather(1, order).masked_fill(~packed_valid, -1),
            ages.gather(1, order).masked_fill(~packed_valid, 0),
        )

    @torch.no_grad()
    def attach(self, obs, previous=None):
        """Preview current observation after saved history without advancing it."""
        observation = obs["agents", "observation"]
        steps = (self.steps if previous is None else previous["_archive_steps"]) + 1
        obs["_archive_steps"] = steps
        for name in self.lengths:
            ids_key, age_key = f"_history_{name}_ids", f"_history_{name}_ages"
            archive_ids, archive_ages = f"_archive_{name}_ids", f"_archive_{name}_ages"
            ids = (self.indices[name] if previous is None else previous[archive_ids]).clone()
            ages = (self.ages[name] if previous is None else previous[archive_ages]) + 1
            ids.masked_fill_(ages >= self.window_steps, -1)
            source = observation[f"{name}_obs"]
            fresh = observation[f"{name}_age_norm"].squeeze(-1) <= 1e-6
            if name == "event":
                fresh &= observation["event_valid"].squeeze(-1) > 0.5
            dtype = torch.uint8 if name == "rgb" else torch.float16
            self.templates[name] = (source.shape[1:], dtype)
            rows = fresh.nonzero(as_tuple=True)[0]
            if rows.numel():
                values = source[rows]
                if name == "rgb" and values.dtype != torch.uint8:
                    mean = values.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                    std = values.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                    values = ((values * std + mean).clamp(0, 1) * 255).round()
                values = values.to(device="cpu", dtype=dtype)
                frame_ids = torch.arange(self.next_id, self.next_id + len(rows), device=self.device)
                self.next_id += len(rows)
                self.frames[name].update(zip(frame_ids.tolist(), values.unbind(0)))
                ids[rows] = torch.cat((ids[rows, 1:], frame_ids[:, None]), dim=1)
                ages[rows] = torch.cat(
                    (ages[rows, 1:], torch.zeros_like(frame_ids[:, None])), dim=1
                )
            ages = ages.clamp(max=self.window_steps - 1)
            obs[archive_ids], obs[archive_ages] = ids, ages
            obs[ids_key], obs[age_key] = self._select(name, ids, ages, steps)
        return obs

    def advance(self, obs, done):
        self.steps.copy_(obs["_archive_steps"])
        for name in self.lengths:
            self.indices[name].copy_(obs[f"_archive_{name}_ids"])
            self.ages[name].copy_(obs[f"_archive_{name}_ages"])
        self.reset(done.squeeze(-1).nonzero(as_tuple=True)[0])

    def clear_features(self):
        for cache in self.features.values():
            cache.clear()

    def prune(self):
        for name in self.lengths:
            live = set(self.indices[name].flatten().tolist())
            for frame_id in list(self.frames[name]):
                if frame_id not in live:
                    del self.frames[name][frame_id]
                    self.features[name].pop(frame_id, None)

    @contextmanager
    def replay(self, rollout):
        """Stage only this rollout's unique raw frames for all PPO epochs."""
        if self._replay_banks:
            raise RuntimeError("A history replay is already active")
        try:
            with torch.no_grad():
                for name in self.lengths:
                    keys = torch.unique(rollout[f"_history_{name}_ids"]).tolist()
                    keys = [key for key in keys if key >= 0]
                    shape, dtype = self.templates[name]
                    bank = torch.stack(
                        [
                            torch.zeros(shape, dtype=dtype),
                            *(self.frames[name][key] for key in keys),
                        ]
                    ).to(self.device)
                    self._replay_banks[name] = (
                        bank,
                        torch.tensor([-1, *keys], device=self.device, dtype=torch.long),
                    )
            yield
        finally:
            self._replay_banks.clear()

    def encode(self, name, ids, encoder, dim):
        """Cache frame features only during no-grad collection."""
        parameter = next(encoder.parameters())
        device, dtype = parameter.device, parameter.dtype
        training_graph = torch.is_grad_enabled()
        tensor_replay = name in self._replay_banks
        unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
        if tensor_replay:
            bank, bank_ids = self._replay_banks[name]
            missing = torch.searchsorted(bank_ids, unique)
            chunks = []
        else:
            keys = unique.tolist()
            valid_keys = [key for key in keys if key >= 0]
            cache = {} if training_graph else self.features[name]
            missing = [key for key in valid_keys if key not in cache]
        chunk_size = (
            self.event_encoder_batch_size if name == "event" else self.rgb_encoder_batch_size
        )
        for start in range(0, len(missing), chunk_size):
            batch_keys = missing[start : start + chunk_size]
            if tensor_replay:
                images = bank.index_select(0, batch_keys)
            else:
                images = torch.stack([self.frames[name][key] for key in batch_keys]).to(device)
            if name == "event":
                images = images.to(dtype)
            encoded = encoder(images)
            if tensor_replay:
                chunks.append(encoded)
            else:
                cache.update(zip(batch_keys, encoded.unbind(0)))
        if tensor_replay:
            # Encode a placeholder so DDP sees both encoders even when a modality is absent.
            table = torch.cat(chunks, dim=0)
            table = table.masked_fill((unique < 0).unsqueeze(-1), 0.0)
        else:
            zero = torch.zeros(dim, device=device, dtype=dtype)
            if not valid_keys and training_graph:
                shape, image_dtype = self.templates[name]
                dummy = torch.zeros((1, *shape), device=device, dtype=image_dtype)
                if name == "event":
                    dummy = dummy.to(dtype)
                zero = encoder(dummy)[0] * 0.0
            table = torch.stack([zero if key < 0 else cache[key] for key in keys])
        return table[inverse].reshape(*ids.shape, dim)


def _normalize_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    elif "model" in state_dict:
        state_dict = state_dict["model"]

    normalized = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        normalized[key] = value
    return normalized


def _extract_mobilenet_features_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    state_dict = _normalize_state_dict_keys(state_dict)

    if any(key.startswith("features.") for key in state_dict):
        return {
            key[len("features.") :]: value
            for key, value in state_dict.items()
            if key.startswith("features.")
        }

    return state_dict


def _load_mobilenet_v3_small_features(
    target_features: nn.Sequential,
    pretrained_path: str | None = None,
) -> None:
    if pretrained_path:
        checkpoint = torch.load(pretrained_path, map_location="cpu")
        feature_state = _extract_mobilenet_features_state_dict(checkpoint)
        source = pretrained_path
    else:
        try:
            from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        except ImportError as exc:
            raise RuntimeError(
                "MobileNetV3-Small pretrained RGB backbone requires torchvision, "
                "or set rgb_pretrained_path to a local TorchVision checkpoint."
            ) from exc

        weights = MobileNet_V3_Small_Weights.DEFAULT
        model = mobilenet_v3_small(weights=weights)
        feature_state = model.features.state_dict()
        source = "torchvision MobileNet_V3_Small_Weights.DEFAULT"

    target_features.load_state_dict(feature_state, strict=True)
    print(
        f"[RGBEncoder] Loaded MobileNetV3-Small RGB backbone from {source}; "
        "BatchNorm running statistics are frozen"
    )


def _make_divisible(value: int, divisor: int = 8, min_value: int | None = None) -> int:
    if min_value is None:
        min_value = divisor
    new_value = max(min_value, int(value + divisor / 2) // divisor * divisor)
    if new_value < 0.9 * value:
        new_value += divisor
    return new_value


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: int = 3,
        stride: int = 1,
        groups: int = 1,
        activation: type[nn.Module] = nn.Hardswish,
    ):
        padding = (kernel - 1) // 2
        super().__init__(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch, eps=0.001, momentum=0.01),
            activation(inplace=True),
        )


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, squeeze_channels: int):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, squeeze_channels, 1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(squeeze_channels, channels, 1)
        self.scale = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.avgpool(x)
        scale = self.fc1(scale)
        scale = self.act(scale)
        scale = self.fc2(scale)
        scale = self.scale(scale)
        return x * scale


class InvertedResidual(nn.Module):
    def __init__(
        self,
        in_ch: int,
        kernel: int,
        expanded_ch: int,
        out_ch: int,
        use_se: bool,
        activation: str,
        stride: int,
    ):
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"MobileNetV3 stride should be 1 or 2, got {stride}")

        act_layer = nn.ReLU if activation == "RE" else nn.Hardswish
        layers: list[nn.Module] = []
        if expanded_ch != in_ch:
            layers.append(ConvBNAct(in_ch, expanded_ch, kernel=1, activation=act_layer))

        layers.append(
            ConvBNAct(
                expanded_ch,
                expanded_ch,
                kernel=kernel,
                stride=stride,
                groups=expanded_ch,
                activation=act_layer,
            )
        )

        if use_se:
            squeeze_ch = _make_divisible(expanded_ch // 4)
            layers.append(SqueezeExcitation(expanded_ch, squeeze_ch))

        layers.append(
            nn.Sequential(
                nn.Conv2d(expanded_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch, eps=0.001, momentum=0.01),
            )
        )

        self.block = nn.Sequential(*layers)
        self.use_res_connect = stride == 1 and in_ch == out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.block(x)
        if self.use_res_connect:
            result = result + x
        return result


class MobileNetV3SmallFeatures(nn.Module):
    """Torchvision-compatible MobileNetV3-Small with frozen BatchNorm stats."""

    output_channels = 576

    def __init__(self, in_channels: int = 3):
        super().__init__()
        if in_channels != 3:
            raise ValueError(f"MobileNetV3-Small expects 3 channels, got {in_channels}")

        layers: list[nn.Module] = [
            ConvBNAct(in_channels, 16, kernel=3, stride=2, activation=nn.Hardswish),
            InvertedResidual(16, 3, 16, 16, True, "RE", 2),
            InvertedResidual(16, 3, 72, 24, False, "RE", 2),
            InvertedResidual(24, 3, 88, 24, False, "RE", 1),
            InvertedResidual(24, 5, 96, 40, True, "HS", 2),
            InvertedResidual(40, 5, 240, 40, True, "HS", 1),
            InvertedResidual(40, 5, 240, 40, True, "HS", 1),
            InvertedResidual(40, 5, 120, 48, True, "HS", 1),
            InvertedResidual(48, 5, 144, 48, True, "HS", 1),
            InvertedResidual(48, 5, 288, 96, True, "HS", 2),
            InvertedResidual(96, 5, 576, 96, True, "HS", 1),
            InvertedResidual(96, 5, 576, 96, True, "HS", 1),
            ConvBNAct(96, self.output_channels, kernel=1, activation=nn.Hardswish),
        ]
        self.features = nn.Sequential(*layers)
        self._init_weights()
        self._freeze_batch_norm_stats()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _freeze_batch_norm_stats(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._freeze_batch_norm_stats()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


def _conv_block(
    in_ch: int,
    out_ch: int,
    kernel: int = 3,
    stride: int = 1,
    padding: int = 1,
    num_groups: int = 8,
) -> nn.Sequential:
    """Conv2d + GroupNorm + SiLU building block."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
        nn.GroupNorm(num_groups=min(num_groups, out_ch), num_channels=out_ch),
        nn.SiLU(inplace=True),
    )


class RGBEncoder(nn.Module):
    """MobileNetV3-Small RGB encoder -> [B, feat_dim]."""

    def __init__(
        self,
        in_channels: int = 3,
        feat_dim: int = 128,
        pretrained: bool = False,
        pretrained_path: str | None = None,
    ):
        super().__init__()
        if in_channels != 3:
            raise ValueError(f"MobileNetV3 RGBEncoder expects 3 channels, got {in_channels}")

        self.features = MobileNetV3SmallFeatures(in_channels=in_channels)
        if pretrained:
            _load_mobilenet_v3_small_features(
                self.features.features,
                pretrained_path=pretrained_path,
            )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.head = nn.Sequential(
            nn.Linear(self.features.output_channels, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.to(dtype=self.imagenet_mean.dtype).div_(255.0)
            x = (x - self.imagenet_mean) / self.imagenet_std
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


class EventEncoder(nn.Module):
    """Encode two-channel event maps into [B, feat_dim] features."""

    def __init__(self, in_channels: int = 20, feat_dim: int = 128):
        super().__init__()
        self.temporal_mixer = _conv_block(
            in_channels, 16, kernel=1, stride=1, padding=0, num_groups=4
        )
        self.conv = nn.Sequential(
            _conv_block(16, 24, kernel=5, stride=2, padding=2),
            _conv_block(24, 24, kernel=3, stride=1, padding=1),
            _conv_block(24, 48, kernel=3, stride=2, padding=1),
            _conv_block(48, 48, kernel=3, stride=1, padding=1),
            _conv_block(48, 96, kernel=3, stride=2, padding=1),
            _conv_block(96, 96, kernel=3, stride=1, padding=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Linear(96, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal_mixer(x)
        x = self.conv(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


class WindowRgbEventPerception(nn.Module):
    """Decision-token attention over a fixed window of raw visual observations."""

    def __init__(
        self,
        state_dim,
        rgb_channels=3,
        event_channels=2,
        window_steps=50,
        dim=128,
        heads=4,
        layers=4,
        rgb_pretrained=False,
        rgb_pretrained_path=None,
    ):
        super().__init__()
        if window_steps <= 0 or window_steps % 5:
            raise ValueError(
                "window_steps must be a positive multiple of 5 (RGB 10 Hz/Event 50 Hz)"
            )
        if dim <= 0 or heads <= 0 or dim % heads or layers <= 0:
            raise ValueError("Invalid Transformer dimensions, heads or layers")
        self.dim = dim
        self.window_steps = window_steps
        self.history = None
        self.rgb_encoder = RGBEncoder(rgb_channels, dim, rgb_pretrained, rgb_pretrained_path)
        self.event_encoder = EventEncoder(event_channels, dim)
        self.state_projection = nn.Sequential(nn.Linear(state_dim, dim), nn.LayerNorm(dim))
        self.position_embedding = nn.Embedding(window_steps, dim)
        self.modality_embedding = nn.Embedding(4, dim)
        self.decision_token = nn.Parameter(torch.empty(1, 1, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(dim),
            enable_nested_tensor=False,
        )
        for block in self.encoder.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        nn.init.normal_(self.decision_token, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        nn.init.normal_(self.modality_embedding.weight, std=0.02)

    def forward(self, rgb_ids, rgb_ages, event_ids, event_ages, state):
        if self.history is None:
            raise RuntimeError("Attach an ObservationHistory before policy inference")
        tokens, masks, token_ages = [], [], []
        for modality, name, ids, ages, encoder in (
            (0, "rgb", rgb_ids, rgb_ages, self.rgb_encoder),
            (1, "event", event_ids, event_ages, self.event_encoder),
        ):
            features = self.history.encode(name, ids, encoder, self.dim)
            age_embedding = self.position_embedding(self.window_steps - 1 - ages)
            tokens.append(features + age_embedding + self.modality_embedding.weight[modality])
            masks.append(ids < 0)
            token_ages.append(ages)
        visual = torch.cat(tokens, dim=1)
        visual_mask = torch.cat(masks, dim=1)
        # Sort by age, preserving RGB before Event for simultaneous captures.
        ages = torch.cat(token_ages, dim=1)
        order = torch.argsort(ages, dim=1, descending=True, stable=True)
        visual = visual.gather(1, order[..., None].expand(-1, -1, self.dim))
        visual_mask = visual_mask.gather(1, order)
        state_token = self.state_projection(state).unsqueeze(1) + self.modality_embedding.weight[2]
        decision = (
            self.decision_token.expand(state.shape[0], -1, -1) + self.modality_embedding.weight[3]
        )
        sequence = torch.cat((visual, state_token, decision), dim=1)
        padding = torch.cat((visual_mask, visual_mask.new_zeros((state.shape[0], 2))), dim=1)
        return self.encoder(sequence, src_key_padding_mask=padding)[:, -1]
