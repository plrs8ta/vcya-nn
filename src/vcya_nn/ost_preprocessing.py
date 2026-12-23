from datetime import timedelta
from pathlib import Path

import polars as pl


MIN_OPERATING_ROWS = 60
EMBARGO = timedelta(hours=24)


def scan_windows(path: Path, *, training: bool, interval: str = "1h") -> pl.LazyFrame:
    rows = pl.scan_parquet(path)
    key = pl.col("segment_id")
    if training:
        timestamp = pl.col("datetime")
        if rows.collect_schema()["datetime"] == pl.String:
            timestamp = timestamp.str.to_datetime(time_zone="UTC")
        key = timestamp.cast(pl.Datetime("us", "UTC")).dt.truncate(interval)

    wind, power = pl.col("wind_speed"), pl.col("power_output")
    direction = pl.col("relative_wind_direction")
    operating = (
        (pl.col("turbine_status") == 10) & wind.is_finite() & (wind > 0)
        & power.is_finite() & (power > 0) & direction.is_finite()
    ).fill_null(False)
    return (
        rows.with_columns(pl.col("wind_speed", "power_output", "relative_wind_direction").cast(pl.Float64))
        .with_columns(
            key.alias("window_id"), operating.alias("operating"),
            pl.when(direction.is_finite()).then(((direction % 360 + 540) % 360) - 180).alias("vane"),
        )
    )


def window_counts(*, training: bool) -> list[pl.Expr]:
    counts = [pl.len().alias("n_rows"), pl.col("operating").sum().alias("n_operating")]
    if training:
        label = pl.col("yaw_offset")
        counts.extend([label.min(), label.max().alias("max_offset"),
                       label.is_finite().sum().alias("n_labelled")])
    return counts


def homogeneous_hours(windows: pl.DataFrame) -> pl.DataFrame:
    return windows.filter(
        pl.col("window_id").is_not_null()
        & (pl.col("n_labelled") == pl.col("n_rows"))
        & (pl.col("yaw_offset") == pl.col("max_offset"))
    )


def measurement_blocks(hours: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    changed = pl.col("yaw_offset") != pl.col("yaw_offset").shift()
    gap = pl.col("window_id").diff() > timedelta(hours=48)
    hours = hours.sort("window_id").with_columns(
        (changed | gap).fill_null(True).cast(pl.Int64).cum_sum().alias("block")
    )
    blocks = hours.group_by("block", maintain_order=True).agg(
        pl.col("yaw_offset").first(), pl.col("n_rows").sum(),
        pl.col("window_id").min().alias("first_hour"),
        pl.col("window_id").max().alias("last_hour"),
    )
    return hours, blocks


def holdout_blocks(blocks: pl.DataFrame) -> pl.DataFrame:
    if blocks.is_empty():
        raise ValueError("No fully labelled, homogeneous training hours.")
    selected = []
    for (angle,), group in blocks.sort("block").group_by("yaw_offset", maintain_order=True):
        if group.height < 2:
            raise ValueError(f"{angle}° has fewer than two separate measurement blocks.")
        fraction = group["n_rows"] / group["n_rows"].sum()
        selected.append(group.slice((fraction - 0.20).abs().arg_min(), 1))
    return pl.concat(selected).sort("yaw_offset")


def outside_embargo(held: pl.DataFrame) -> pl.Expr:
    train_mask = pl.lit(True)
    for start, end in held.select("first_hour", "last_hour").iter_rows():
        train_mask &= ~pl.col("window_id").is_between(start - EMBARGO, end + EMBARGO)
    return train_mask


def split_blocks(hours: pl.DataFrame, held: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    is_held = pl.col("block").is_in(held["block"].to_list())
    return hours.filter(~is_held & outside_embargo(held)), hours.filter(is_held)


def tuning_split(windows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    hours, blocks = measurement_blocks(homogeneous_hours(windows))
    development, _ = split_blocks(hours, holdout_blocks(blocks))
    if development.is_empty():
        raise ValueError("No training hours remain after the outer holdout and embargo.")
    tuning = pl.concat([
        block.slice(4 * block.height // 5)
        for block in development.partition_by("block", maintain_order=True)
    ])
    ranges = tuning.group_by("block").agg(
        pl.col("window_id").min().alias("first_hour"),
        pl.col("window_id").max().alias("last_hour"),
    )
    return development.filter(outside_embargo(ranges)), tuning


def eligible_hours(hours: pl.DataFrame) -> pl.DataFrame:
    return hours.filter(pl.col("n_operating") >= MIN_OPERATING_ROWS)
