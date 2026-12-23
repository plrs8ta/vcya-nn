from collections import Counter
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import polars as pl

from vcya_nn import ost_preprocessing


@dataclass
class BaselineConfig:
    epochs: int = 100

    def __post_init__(self):
        if self.epochs < 1:
            raise ValueError("Reference length must be positive.")


class ZeroBaseline:
    def predict(self, hours):
        return [0.0] * len(hours)


class VaneBaseline:
    def __init__(self, center):
        self.center = center

    def predict(self, path, hours=None):
        return predict(path, self.center, hours)


def read_hour_counts(path: Path, *, training: bool) -> pl.DataFrame:
    return (ost_preprocessing.scan_windows(path, training=training).group_by("window_id")
            .agg(*ost_preprocessing.window_counts(training=training)).sort("window_id").collect(engine="streaming"))


def read_vane_hours(path):
    rows = ost_preprocessing.scan_windows(path, training=True)
    vane = pl.col("vane").radians()
    active = pl.col("operating")
    return (rows.group_by("window_id").agg(
        *ost_preprocessing.window_counts(training=True),
        pl.when(active).then(vane.sin()).mean().alias("vane_sin"),
        pl.when(active).then(vane.cos()).mean().alias("vane_cos"),
    ).sort("window_id").collect(engine="streaming"))


def score(split, hours, *, by_row=False):
    counts = Counter()
    for angle, rows in zip(hours["yaw_offset"], hours["n_rows"]):
        if angle not in (0, 4, 6):
            raise ValueError(f"Unexpected yaw label {angle}°")
        counts[int(angle)] += rows if by_row else 1
    n = sum(counts.values())
    if not n:
        raise ValueError(f"No observations in {split}.")
    mse = sum(angle**2 * count for angle, count in counts.items()) / n
    return dict(
        split=split, unit="row" if by_row else "hour", n=n,
        count_0=counts[0], count_4=counts[4], count_6=counts[6],
        prediction_deg=0, p_0=1, p_4=0, p_6=0,
        rmse_deg=sqrt(mse), mse_deg2=mse,
        cross_entropy_nats="+inf" if counts[4] or counts[6] else "0",
    )


WINDOW_S = 600
COVERAGE_CHECKS_S = (60, 90, 180, 300)
NS = 1_000_000_000


def reference_angle(train: pl.DataFrame) -> float:
    n = train["n_operating"].to_numpy()
    s, c = (np.sum(n * train[name].to_numpy()) for name in ("vane_sin", "vane_cos"))
    if not np.hypot(s, c) > 1e-10 * n.sum():
        raise ValueError("No well-defined training wind direction.")
    return float(np.degrees(np.arctan2(s, c)))


def wrap(degrees):
    return (degrees + 180) % 360 - 180


def rolling(t_ns, vane, operating, center):
    if (np.diff(t_ns) < 0).any():
        raise ValueError("Expected chronological rows within a segment.")
    theta = np.radians(np.where(operating, vane, 0.0))
    count = np.r_[0, operating.cumsum()]
    sine = np.r_[0., (np.sin(theta) * operating).cumsum()]
    cosine = np.r_[0., (np.cos(theta) * operating).cumsum()]
    left = np.searchsorted(t_ns, t_ns - WINDOW_S * NS, side="right")
    n = count[1:] - count[left]
    s, c = sine[1:] - sine[left], cosine[1:] - cosine[left]
    defined = (n > 0) & (np.hypot(s, c) > 1e-8)
    angle = np.degrees(np.arctan2(s, c))

    common = operating & defined & (n * 10 >= 9 * WINDOW_S)
    if common.any():
        common &= t_ns - t_ns[operating][0] >= WINDOW_S * NS
        for seconds in COVERAGE_CHECKS_S:
            start = np.searchsorted(t_ns, t_ns - seconds * NS, side="right")
            common &= (count[1:] - count[start]) * 10 >= 9 * seconds
    return {
        "pred_600s": np.where(defined, wrap(angle - center), 0.0),
        "has_data_600s": defined,
        "common": common,
    }


def predict(path: Path, center: float, hours: pl.DataFrame | None = None):
    labelled = hours is not None
    rows = ost_preprocessing.scan_windows(path, training=labelled)
    if labelled:
        rows = rows.join(hours.select("window_id").lazy(), on="window_id", how="inner")
        time = pl.col("datetime")
        if rows.collect_schema()["datetime"] == pl.String:
            time = time.str.to_datetime(time_zone="UTC")
        time = time.cast(pl.Datetime("ns", "UTC")).alias("datetime")
        fields, order = [time, "yaw_offset"], ["window_id", "datetime"]
    else:
        fields, order = ["segment_time", "row_id"], ["window_id", "segment_time", "row_id"]
    frame = rows.select("window_id", "vane", "operating", *fields).sort(order).collect(engine="streaming")
    if frame.is_empty():
        raise ValueError(f"No rows selected from {path}.")
    times = (frame["datetime"].to_physical().to_numpy() if labelled
             else frame["segment_time"].to_numpy() * NS)
    vane, active = frame["vane"].to_numpy(), frame["operating"].to_numpy()
    sizes = frame.group_by("window_id", maintain_order=True).len()["len"]
    columns = {}
    start = 0
    for size in sizes:
        section = slice(start, start + size)
        values = rolling(times[section], vane[section], active[section], center)
        if not columns:
            columns = {key: np.empty(len(frame), dtype=v.dtype) for key, v in values.items()}
        for key, values_for_segment in values.items():
            columns[key][section] = values_for_segment
        start += size
    return frame.with_columns(pl.Series(key, values) for key, values in columns.items())


def scores(split, frame, center):
    matched = frame.filter(pl.col("common"))
    if matched.is_empty():
        raise ValueError(f"No complete windows in {split}.")
    y = matched["yaw_offset"].to_numpy()
    p = matched["pred_600s"].to_numpy()
    raw = wrap(p + center)
    mse = np.mean((p - y) ** 2)
    metrics = dict(
        split=split, window_s=WINDOW_S, frames=len(y), reference_deg=center,
        raw_rmse_deg=np.sqrt(np.mean((raw - y) ** 2)),
        rmse_deg=np.sqrt(mse), mse_deg2=mse, mae_deg=np.mean(np.abs(p - y)),
        zero_rmse_deg=np.sqrt(np.mean(y ** 2)),
    )
    groups = []
    for angle in np.unique(y):
        values = p[y == angle]
        groups.append(dict(split=split, window_s=WINDOW_S, yaw_offset=angle, frames=len(values),
                           mean_pred_deg=values.mean(), sd_deg=values.std(),
                           rmse_deg=np.sqrt(np.mean((values - angle) ** 2))))
    return metrics, groups
