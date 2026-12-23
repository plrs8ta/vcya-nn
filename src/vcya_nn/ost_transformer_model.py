from dataclasses import InitVar, dataclass
from math import sqrt
from pathlib import Path

import polars as pl
import torch
from torch import nn

from vcya_nn import ost_preprocessing

ANGLES = (0.0, 4.0, 6.0)
LOSSES = ("mse", "cross_entropy")

SCALARS = (
    "wind_speed", "power_output", "rotor_speed", "generator_speed",
    "generator_temperature", "supply_voltage", "blade_pitch_deg",
)
SENSORS = (*SCALARS, "relative_wind_direction")
CHANNELS = (*SCALARS, "vane_sin", "vane_cos")
VALIDATION_SAMPLES = 8


@dataclass
class AttentionData:
    train_x: torch.Tensor
    train_y: torch.Tensor
    counts: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    val_hours: pl.DataFrame
    normalization: dict

    def sample_epoch(self, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        offsets = (torch.rand(len(self.counts), generator=generator, dtype=torch.float64) * self.counts).long()
        indices = self.counts.cumsum(0) - self.counts + offsets
        order = torch.randperm(len(indices), generator=generator)
        return self.train_x[indices[order]], self.train_y[order]


def load_datasets(path: Path) -> AttentionData:
    rows = ost_preprocessing.scan_windows(path, training=True).with_columns(
        (pl.col("operating") & pl.all_horizontal(pl.col(*SCALARS).is_finite())).fill_null(False).alias("operating")
    )
    hours = rows.group_by("window_id").agg(*ost_preprocessing.window_counts(training=True)).collect(engine="streaming")
    train, val = map(ost_preprocessing.eligible_hours, ost_preprocessing.tuning_split(hours))
    if train.is_empty() or val.is_empty():
        raise ValueError("Both splits must contain operating hours.")

    selected = pl.concat([train, val])
    keys = selected.select("window_id").with_row_index("hour")
    vane = pl.col("vane").radians()
    observed = (
        rows.filter(pl.col("operating"))
        .select("window_id", "datetime", pl.col(*SCALARS).cast(pl.Float32),
                vane.sin().cast(pl.Float32).alias("vane_sin"), vane.cos().cast(pl.Float32).alias("vane_cos"))
        .join(keys.lazy(), on="window_id", how="inner")
        .sort("hour", "datetime")
        .collect(engine="streaming")
    )
    counts = selected["n_operating"].cast(pl.Int64).to_torch()
    if not torch.equal(observed["hour"].cast(pl.Int64).to_torch().bincount(), counts):
        raise ValueError("SCADA observations do not match the selected hours.")
    raw = observed.select(CHANNELS).to_torch(dtype=pl.Float32).contiguous()
    del observed
    if not raw.isfinite().all():
        raise ValueError("Cannot normalize non-finite sensor values.")

    n = len(train)
    train_x = raw[:counts[:n].sum()]
    std, mean = torch.std_mean(train_x.double(), dim=0, correction=0)
    mean, std = mean.float(), std.float().clamp_min(1e-6)
    starts = counts.cumsum(0) - counts
    k = VALIDATION_SAMPLES
    indices = starts[n:, None] + counts[n:, None] * (2 * torch.arange(k) + 1) // (2 * k)
    y = selected["yaw_offset"].cast(pl.Float32).to_torch()
    return AttentionData(
        train_x=(train_x - mean) / std, train_y=y[:n], counts=counts[:n],
        val_x=(raw[indices] - mean) / std, val_y=y[n:], val_hours=val,
        normalization={"features": CHANNELS, "mean": mean.tolist(), "std": std.tolist()},
    )


@dataclass
class TransformerConfig:
    width: int = 16
    heads: int = 2
    layers: int = 2
    ff_width: int = 32
    uniform_attention: bool = False
    loss: str = "mse"
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 100
    patience: InitVar[int] = 0
    seed: int = 42

    def __post_init__(self, patience):
        if self.loss not in LOSSES:
            raise ValueError(f"Choose one loss from {LOSSES}.")
        if min(self.layers, self.epochs, self.batch_size, self.heads, self.width, self.ff_width) < 1:
            raise ValueError("Layer dimensions, batch size and epochs must be positive.")
        if self.width % self.heads:
            raise ValueError("Embedding width must be divisible by the number of heads.")
        if patience:
            raise ValueError("Early stopping requires intermediate validation, which is disabled.")
        if not 0 < self.learning_rate < float("inf"):
            raise ValueError("Use a finite positive learning rate.")


class SensorEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.randn(len(CHANNELS), width) / sqrt(width))
        self.bias = nn.Parameter(torch.randn(len(SENSORS), width) / sqrt(width))

    def forward(self, x):
        if x.ndim != 2 or x.size(-1) != len(CHANNELS):
            raise ValueError(f"Expected a batch of observations with channels {CHANNELS}.")
        scaled = x.unsqueeze(-1) * self.scale
        direction = scaled[:, len(SCALARS):].sum(dim=1, keepdim=True)
        return torch.cat([scaled[:, :len(SCALARS)], direction], dim=1) + self.bias


class SensorBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        d = config.width
        self.attention = nn.MultiheadAttention(d, config.heads, batch_first=True)
        self.uniform_attention = config.uniform_attention
        self.norm1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, config.ff_width), nn.GELU(), nn.Linear(config.ff_width, d))
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x, need_weights):
        keys = torch.zeros_like(x) if self.uniform_attention else x
        context, weights = self.attention(x, keys, x, need_weights=need_weights, average_attn_weights=False)
        x = self.norm1(x + context)
        return self.norm2(x + self.ffn(x)), weights


class YawTransformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.embedding = SensorEmbedding(config.width)
        self.blocks = nn.ModuleList(SensorBlock(config) for _ in range(config.layers))
        self.classification = config.loss == "cross_entropy"
        self.register_buffer("angles", torch.tensor(ANGLES))
        self.output = nn.Linear(config.width, len(ANGLES) if self.classification else 1)
        self.criterion = nn.CrossEntropyLoss() if self.classification else nn.MSELoss()

    def forward(self, x, *, need_weights=False):
        x = self.embedding(x)
        attention = []
        for block in self.blocks:
            x, weights = block(x, need_weights)
            if need_weights:
                attention.append(weights)
        return self.output(x.mean(dim=1)), torch.stack(attention, dim=1) if need_weights else None

    def loss(self, output, degrees):
        if degrees.ndim != 1 or len(degrees) != len(output):
            raise ValueError("Expected one yaw_offset per observation as a vector.")
        if self.classification:
            matches = degrees[:, None] == self.angles
            if not matches.any(dim=1).all():
                raise ValueError(f"Unexpected yaw_offset outside {ANGLES}.")
            return self.criterion(output, matches.long().argmax(dim=1))
        return self.criterion(output.squeeze(-1), degrees)

    def degrees(self, output):
        return output.softmax(dim=-1) @ self.angles if self.classification else output.squeeze(-1)
