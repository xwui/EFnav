import torch
import torch.nn as nn
from torch.distributions import Beta
from torch.distributions import Independent

from typing import List, Tuple

from tensordict.tensordict import TensorDict


def make_mlp(num_units: List[int]) -> nn.Sequential:
    layers = []
    for n in num_units:
        layers.append(nn.LazyLinear(n))
        layers.append(nn.LeakyReLU())
        layers.append(nn.LayerNorm(n))
    return nn.Sequential(*layers)


class IndependentBeta(Independent):
    arg_constraints = {
        "alpha": torch.distributions.constraints.positive,
        "beta": torch.distributions.constraints.positive,
    }

    def __init__(self, alpha: torch.Tensor, beta: torch.Tensor, validate_args=None):
        beta_dist = Beta(alpha, beta, validate_args=validate_args)
        super().__init__(beta_dist, 1, validate_args=validate_args)

    @property
    def mode(self):
        alpha = self.base_dist.concentration1
        beta = self.base_dist.concentration0
        return (alpha - 1) / (alpha + beta - 2)

    @property
    def deterministic_sample(self):
        return self.mode

    def log_prob(self, value):
        value_clipped = value.clamp(1e-6, 1.0 - 1e-6)
        return super().log_prob(value_clipped)


class BetaActor(nn.Module):
    def __init__(self, action_dim: int):
        super().__init__()
        self.action_dim = action_dim
        self.alpha_layer = nn.LazyLinear(action_dim)
        self.beta_layer = nn.LazyLinear(action_dim)
        self.alpha_softplus = nn.Softplus()
        self.beta_softplus = nn.Softplus()

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = 1.0 + self.alpha_softplus(self.alpha_layer(features)) + 1e-6
        beta = 1.0 + self.beta_softplus(self.beta_layer(features)) + 1e-6
        return alpha, beta


class ValueNorm(nn.Module):
    def __init__(self, input_shape: int, beta: float = 0.995, epsilon: float = 1e-5):
        super().__init__()
        self.input_shape = (
            torch.Size((input_shape,)) if isinstance(input_shape, int) else torch.Size(input_shape)
        )
        self.beta = beta
        self.epsilon = epsilon

        self.register_buffer("running_mean", torch.zeros(input_shape))
        self.register_buffer("running_mean_sq", torch.zeros(input_shape))
        self.register_buffer("debiasing_term", torch.tensor(0.0))

        self.reset_parameters()

    def reset_parameters(self):
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self):
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)
        debiased_var = (debiased_mean_sq - debiased_mean**2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    @torch.no_grad()
    def update(self, x: torch.Tensor, distributed=None):
        if distributed is None:
            dim = tuple(range(x.dim() - len(self.input_shape)))
            batch_mean = x.mean(dim=dim)
            batch_sq_mean = (x**2).mean(dim=dim)
        else:
            batch_mean, batch_sq_mean = distributed.batch_moments(
                x,
                feature_ndims=len(self.input_shape),
            )

        weight = self.beta

        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
        self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self.running_mean_var()
        out = (x - mean) / torch.sqrt(var)
        return out

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self.running_mean_var()
        out = x * torch.sqrt(var) + mean
        return out


class GAE(nn.Module):
    def __init__(self, gamma: float = 0.99, lmbda: float = 0.95):
        super().__init__()
        self.register_buffer("gamma", torch.tensor(gamma))
        self.register_buffer("lmbda", torch.tensor(lmbda))

    def forward(
        self,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        done: torch.Tensor,
        value: torch.Tensor,
        next_value: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_steps = terminated.shape[1]
        advantages = torch.zeros_like(reward)
        bootstrap_mask = 1.0 - terminated.float()
        trace_mask = 1.0 - done.float()
        gae = 0

        for step in reversed(range(num_steps)):
            delta = (
                reward[:, step]
                + self.gamma * next_value[:, step] * bootstrap_mask[:, step]
                - value[:, step]
            )
            advantages[:, step] = gae = delta + (
                self.gamma * self.lmbda * trace_mask[:, step] * gae
            )

        returns = advantages + value
        return advantages, returns


def make_sequence_batch(tensordict: TensorDict, num_minibatches: int):
    """Shuffle environment sequences while preserving their time order."""
    if len(tensordict.batch_size) != 2:
        raise ValueError(
            f"Expected rollout batch [num_envs, time], got {tuple(tensordict.batch_size)}"
        )
    num_envs = int(tensordict.batch_size[0])
    if num_minibatches <= 0 or num_minibatches > num_envs:
        raise ValueError(
            f"num_minibatches must be in [1,{num_envs}] for sequence replay, got {num_minibatches}"
        )

    permutation = torch.randperm(num_envs, device=tensordict.device)
    for environment_indices in torch.tensor_split(permutation, num_minibatches):
        if environment_indices.numel() > 0:
            yield tensordict[environment_indices]


class EpisodeStats:
    def __init__(self, keys: List[str]):
        self.keys = keys
        self.data = {k: [] for k in keys}

    def add(self, tensordict: TensorDict):
        if "done" in tensordict.keys(True, True):
            done = tensordict["done"]
        elif ("next", "done") in tensordict.keys(True, True):
            done = tensordict["next", "done"]
        else:
            print("[EpisodeStats.add] WARNING: No 'done' key found!")
            return

        done_flat = done.reshape(-1, done.shape[-1]).squeeze(-1)
        done_mask = done_flat.bool()

        for key in self.keys:
            if key in tensordict.keys(True, True):
                values = tensordict[key]

                if values.dim() > 2:
                    values_flat = values.reshape(-1, *values.shape[2:])
                else:
                    values_flat = values.reshape(-1)

                done_values = values_flat[done_mask]
                if done_values.numel() > 0:
                    self.data[key].append(done_values)

    def pop(self) -> TensorDict:
        result = {}
        for key in self.keys:
            if self.data[key]:
                result[key] = torch.cat(self.data[key], dim=0)
            else:
                result[key] = torch.tensor([])

        self.data = {k: [] for k in self.keys}
        return TensorDict(result, batch_size=[])

    def __len__(self):
        for key in self.keys:
            if self.data[key]:
                return sum(v.shape[0] for v in self.data[key])
        return 0
