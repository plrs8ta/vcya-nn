# %%
from dataclasses import dataclass

import torch
from torch import nn


# %%
@dataclass
class ModelConfig:
    n_layer: int = 1
    n_units: int = 16
    n_features: int = 5
    n_outputs: int = 1
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 5
    seed: int = 42
    unified_nonlinear: nn.Module = nn.Tanh()


# %%
class NeuralNetwork(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        torch.manual_seed(config.seed)

        layers = []
        width = config.n_features
        for _ in range(config.n_layer):
            layers.extend([nn.Linear(width, config.n_units), config.unified_nonlinear])
            width = config.n_units

        layers.append(nn.Linear(width, config.n_outputs))
        self.linear_tanh_stack = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_tanh_stack(x)
