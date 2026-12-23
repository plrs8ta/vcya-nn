from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
import torch
from torch import nn
from torch.utils.data import TensorDataset

from vcya_nn import ost_preprocessing

FEATURES = ["wind_mean", "wind_sd", "power_mean", "vane_sin", "vane_cos"]


@dataclass
class MLPConfig:
    n_layer: int = 1
    n_units: int = 16
    n_features: int = 5
    n_outputs: int = 1
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 100
    seed: int = 42
    unified_nonlinear: nn.Module = field(default_factory=nn.Tanh)


class OSTMLP(nn.Module):
    def __init__(self, config: MLPConfig):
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


def read_windows(path: Path, *, training: bool, interval: str = "1h") -> pl.DataFrame:
    rows = ost_preprocessing.scan_windows(path, training=training, interval=interval)
    wind, power = pl.col("wind_speed"), pl.col("power_output")
    active = pl.col("operating")
    vane = pl.col("vane").radians()
    return (
        rows.group_by("window_id").agg(
            *ost_preprocessing.window_counts(training=training),
            pl.when(active).then(wind).mean().alias("wind_mean"),
            pl.when(active).then(wind).std(ddof=0).alias("wind_sd"),
            pl.when(active).then(power).mean().alias("power_mean"),
            pl.when(active).then(vane.sin()).mean().alias("vane_sin"),
            pl.when(active).then(vane.cos()).mean().alias("vane_cos"),
        )
        .sort("window_id")
        .collect(engine="streaming")
    )


def window_tensors(hours: pl.DataFrame):
    active = ost_preprocessing.eligible_hours(hours)
    x = active.select(FEATURES).to_torch(dtype=pl.Float32)
    y = active.select("yaw_offset").to_torch(dtype=pl.Float32)
    return x, y


def prepare_mlp(path: Path):
    train, validation = ost_preprocessing.tuning_split(read_windows(path, training=True))
    x_train, y_train = window_tensors(train)
    x_val, y_val = window_tensors(validation)
    if not len(y_val):
        raise ValueError("No eligible validation hours.")
    if y_train.unique().numel() < 2:
        raise ValueError("Training needs generating hours from at least two yaw settings.")

    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, correction=0)
    std[std == 0] = 1
    training_data = TensorDataset((x_train - mean) / std, y_train)
    validation_data = TensorDataset((x_val - mean) / std, y_val)
    normalization = {"features": FEATURES, "mean": mean.tolist(), "std": std.tolist()}
    return training_data, validation_data, ost_preprocessing.eligible_hours(validation), normalization


def load_datasets(path: Path) -> tuple[TensorDataset, TensorDataset]:
    return prepare_mlp(path)[:2]
