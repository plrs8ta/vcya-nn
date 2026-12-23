# %%
import argparse
import csv
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader

from vcya_nn import ost_preprocessing, tensorboard as tb
from vcya_nn import ost_mlp_model as mlp, ost_baseline_model as baseline
from vcya_nn.ost_mlp_model import MLPConfig, OSTMLP
from vcya_nn.ost_transformer_model import (
    ANGLES, LOSSES, SENSORS, CHANNELS, AttentionData, TransformerConfig, YawTransformer, load_datasets,
)

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data/ost/train.parquet"
LOGS = PROJECT / "runs/ost_torch/tensorboard"
# %%

@contextmanager
def current_run(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    marker = ".vcya-run"
    if destination.is_symlink() or (destination.exists() and not (destination / marker).is_file()):
        raise FileExistsError(f"Unmanaged output directory: {destination}")
    staging = PROJECT if destination.parent.stat().st_dev == PROJECT.stat().st_dev else destination.parent
    with TemporaryDirectory(dir=staging, prefix=".ost-") as tmp:
        new, previous = Path(tmp) / destination.name, Path(tmp) / "previous"
        yield new
        (new / marker).touch()
        if destination.exists():
            destination.rename(previous)
        try:
            new.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_predictions(directory, hours, predictions):
    hours.select("window_id", "yaw_offset", "n_rows", "n_operating").with_columns(
        pl.Series("prediction", predictions)
    ).write_csv(directory / "validation.csv")


data_path = DATA
log_root = LOGS / "transformer"
config = MLPConfig(n_features=len(mlp.FEATURES))


def train(dataloader: DataLoader, model: nn.Module, loss_fn, optimizer) -> float:
    model.train()
    current = 0
    total_squared_error = 0.0
    for X, y in dataloader:
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_squared_error += loss.item() * len(X)
        current += len(X)

    return sqrt(total_squared_error / current)


def test(dataloader: DataLoader, model: nn.Module, loss_fn, *, return_predictions=False):
    model.eval()
    total_squared_error = 0.0
    count = 0
    predictions = []
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            if return_predictions:
                predictions.append(pred)
            total_squared_error += loss_fn(pred, y).item() * len(X)
            count += len(X)

    rmse = sqrt(total_squared_error / count)
    return (rmse, torch.cat(predictions).flatten()) if return_predictions else rmse


# %%
def make_dataloaders(training_data, validation_data, batch_size):
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    validation_dataloader = DataLoader(validation_data, batch_size=batch_size)
    return train_dataloader, validation_dataloader


def setup(config):
    model = OSTMLP(config)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    return model, loss_fn, optimizer


# %%
def fit(train_dataloader, validation_dataloader, model, loss_fn, optimizer, *,
        output=LOGS / "mlp_mse", val_hours=None, normalization=None):
    config = model.config
    if config.epochs < 1:
        raise ValueError("Epochs must be positive.")
    history = []
    with current_run(output) as directory:
        with tb.SummaryWriter(log_dir=str(directory)) as writer:
            for epoch in range(1, config.epochs + 1):
                rmse = train(train_dataloader, model, loss_fn, optimizer)
                if not isfinite(rmse):
                    raise FloatingPointError(f"Non-finite training RMSE at epoch {epoch}.")
                history.append(dict(epoch=epoch, train_loss=rmse**2, train_rmse=rmse))
                tb.log_epoch(writer, epoch, rmse, "mse", rmse**2)
                if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
                    print(f"Epoch {epoch}/{config.epochs} | train RMSE {rmse:.5f}°", flush=True)

            val_rmse, predictions = test(validation_dataloader, model, loss_fn, return_predictions=True)
            if not isfinite(val_rmse):
                raise FloatingPointError("Non-finite final validation RMSE.")
            tb.log_final(writer, config.epochs, val_rmse, config)
        torch.save(model.state_dict(), directory / "model.pth")
        pl.DataFrame(history).write_csv(directory / "history.csv")
        write_json(directory / "metrics.json", {
            "config": tb.hparams(config), "normalization": normalization,
            "training_hours": len(train_dataloader.dataset), "validation_hours": len(predictions),
            "last_epoch": config.epochs, "validation_rmse": val_rmse, "validation_mse": val_rmse**2,
        })
        if val_hours is not None:
            write_predictions(directory, val_hours, predictions.tolist())
    print(f"{output} | final validation RMSE {val_rmse:.5f}°")
    return output / "model.pth"


# %%
def load_mlp_model(config, model_path):
    model = OSTMLP(config)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    return model


def run_mlp(settings, *, path=data_path, output=LOGS / "mlp_mse"):
    training_data, validation_data, hours, normalization = mlp.prepare_mlp(path)
    loaders = make_dataloaders(training_data, validation_data, settings.batch_size)
    print(f"Training hours {len(training_data)} | validation hours {len(validation_data)}")
    return fit(*loaders, *setup(settings), output=output, val_hours=hours, normalization=normalization)


# %%
def train_epoch(model, data, optimizer, generator, batch_size):
    model.train()
    x, y = data.sample_epoch(generator)
    total_loss = squared_error = 0.0
    for inputs, target in zip(x.split(batch_size), y.split(batch_size)):
        optimizer.zero_grad()
        output, _ = model(inputs)
        loss = model.loss(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(inputs)
        squared_error += (model.degrees(output.detach()) - target).square().sum().item()
    return total_loss / len(y), sqrt(squared_error / len(y))


@torch.no_grad()
def predict_hours(model, x, *, need_weights=False):
    model.eval()
    output, weights = model(x.flatten(0, 1), need_weights=need_weights)
    hours = x.shape[:2]
    prediction = model.degrees(output).reshape(hours).mean(dim=1)
    if need_weights:
        weights = weights.unflatten(0, hours).mean(dim=1)
    return prediction, weights


def errors(prediction, target):
    error = prediction - target
    return error.square().mean().sqrt().item(), error.abs().mean().item()


def fit_transformer(model, data: AttentionData, config: TransformerConfig, writer):
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    generator = torch.Generator().manual_seed(20_000 + config.seed)
    history = []
    elapsed = 0.0
    for epoch in range(1, config.epochs + 1):
        start = perf_counter()
        loss, train_rmse = train_epoch(model, data, optimizer, generator, config.batch_size)
        duration = perf_counter() - start
        if not isfinite(loss) or not isfinite(train_rmse):
            raise FloatingPointError(f"Non-finite loss or RMSE at epoch {epoch}.")
        elapsed += duration
        record = dict(epoch=epoch, train_loss=loss, train_rmse=train_rmse,
                      train_ms=1000 * duration, elapsed_s=elapsed)
        history.append(record)
        tb.log_epoch(writer, epoch, train_rmse, config.loss, loss)
    return history


# %%
def load_transformer_model(run_dir: Path, *, best=False):
    metrics = json.loads((run_dir / "metrics.json").read_text())
    if tuple(metrics["normalization"]["features"]) != CHANNELS or tuple(metrics["angles"]) != ANGLES:
        raise ValueError("Checkpoint uses a different channel order or yaw settings.")
    metrics["config"].pop("patience", None)
    model = YawTransformer(TransformerConfig(**metrics["config"]))
    path = run_dir / ("last.pth" if "best_epoch" in metrics and not best else "model.pth")
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval(), metrics["normalization"]


def run_transformer(config: TransformerConfig, data: AttentionData, run_dir: Path):
    torch.manual_seed(config.seed)
    model = YawTransformer(config)
    run_dir.mkdir(parents=True, exist_ok=False)
    with tb.SummaryWriter(log_dir=str(run_dir)) as writer:
        history = fit_transformer(model, data, config, writer)
        torch.save(model.state_dict(), run_dir / "model.pth")
        start = perf_counter()
        pred, weights = predict_hours(model, data.val_x, need_weights=True)
        rmse, mae = errors(pred, data.val_y)
        validation_seconds = perf_counter() - start
        if not isfinite(rmse) or not isfinite(mae):
            raise FloatingPointError("Non-finite final validation error.")
        tb.log_final(writer, config.epochs, rmse, config)
        for layer, layer_weights in enumerate(weights[0], start=1):
            tb.log_attention(writer, layer_weights, data.val_hours["window_id"][0], config.epochs,
                             sensors=SENSORS, layer=layer)

    train_seconds = history[-1]["elapsed_s"]
    metrics = {
        "config": asdict(config), "normalization": data.normalization, "sensors": SENSORS,
        "angles": ANGLES, "parameters": sum(p.numel() for p in model.parameters()),
        "training_hours": len(data.train_y), "validation_hours": len(data.val_y),
        "validation_samples_per_hour": data.val_x.size(1),
        "validation_rmse": rmse, "validation_mse": rmse**2, "validation_mae": mae,
        "last_epoch": config.epochs, "last_rmse": rmse, "last_mae": mae,
        "train_ms_per_epoch": median(r["train_ms"] for r in history),
        "train_seconds": train_seconds, "validation_ms": 1000 * validation_seconds,
        "train_validation_seconds": train_seconds + validation_seconds,
    }
    write_json(run_dir / "metrics.json", metrics)
    pl.DataFrame(history).write_csv(run_dir / "history.csv")
    write_predictions(run_dir, data.val_hours, pred.tolist())
    torch.save({"sensors": SENSORS, "weights": weights}, run_dir / "attention.pt")
    print(f"{run_dir.name} | final RMSE {rmse:.5f}° MAE {mae:.5f}°"
          f" | train {metrics['train_ms_per_epoch']:.2f} ms/epoch", flush=True)
    return metrics


def summarize(runs):
    summary = {}
    for loss in LOSSES:
        group = [r for r in runs if r["config"]["loss"] == loss]
        if not group:
            continue
        scores = [r["last_rmse"] for r in group]
        summary[loss] = {
            "seeds": len(group), "parameters": group[0]["parameters"],
            "last_rmse_mean": mean(scores), "last_rmse_std": stdev(scores) if len(scores) > 1 else None,
            "last_mae_mean": mean(r["last_mae"] for r in group),
            "train_ms_per_epoch_median": median(r["train_ms_per_epoch"] for r in group),
            "train_seconds_median": median(r["train_seconds"] for r in group),
            "train_validation_seconds_median": median(r["train_validation_seconds"] for r in group),
        }
    return summary


def transformer_experiment(data, base: TransformerConfig, losses=LOSSES, seeds=None):
    seeds = [base.seed] if seeds is None else list(seeds)
    if not seeds or not losses or len(set(seeds)) != len(seeds) or len(set(losses)) != len(losses):
        raise ValueError("Provide distinct seeds and loss choices.")
    directory = log_root
    if len(seeds) > 1:
        directory = log_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f_sensor")
    print(f"Training hours {len(data.train_y)} | validation hours {len(data.val_y)} | {directory}", flush=True)
    for loss in losses:
        model = YawTransformer(replace(base, loss=loss))
        optimizer = torch.optim.SGD(model.parameters(), lr=base.learning_rate)
        train_epoch(model, data, optimizer, torch.Generator().manual_seed(1), base.batch_size)
    runs = []
    for i, seed in enumerate(seeds):
        order = losses if i % 2 == 0 else reversed(losses)
        for loss in order:
            current = replace(base, loss=loss, seed=seed)
            with current_run(directory / f"{loss}_seed{seed}") as run_dir:
                runs.append(run_transformer(current, data, run_dir))
    report = {
        "torch_version": torch.__version__, "cpu_threads": torch.get_num_threads(),
        "seeds": seeds, "epochs": base.epochs, "learning_rate": base.learning_rate,
        "training_hours": len(data.train_y), "validation_hours": len(data.val_y),
        "summary": summarize(runs),
    }
    write_json(directory / "summary.json", report)
    print(json.dumps(report, indent=2))
    return directory


def run_zero_baseline(settings: baseline.BaselineConfig, *, path=DATA, output=LOGS / "baseline_zero_deg"):
    windows = baseline.read_hour_counts(path, training=True)
    train_hours, val_hours = map(ost_preprocessing.eligible_hours, ost_preprocessing.tuning_split(windows))
    hours, blocks = ost_preprocessing.measurement_blocks(ost_preprocessing.homogeneous_hours(windows))
    _, held = ost_preprocessing.split_blocks(hours, ost_preprocessing.holdout_blocks(blocks))
    training = baseline.score("train_eligible", train_hours)
    validation = baseline.score("validation_eligible", val_hours)
    scores = [
        training, validation,
        baseline.score("holdout_eligible", ost_preprocessing.eligible_hours(held)),
        baseline.score("holdout_all", held, by_row=True),
    ]
    with current_run(output) as directory:
        directory.mkdir()
        with (directory / "metrics.csv").open("w", newline="") as f:
            table = csv.DictWriter(f, fieldnames=training.keys())
            table.writeheader()
            table.writerows(scores)
        write_predictions(directory, val_hours, baseline.ZeroBaseline().predict(val_hours))
        with tb.SummaryWriter(log_dir=str(directory)) as writer:
            tb.log_baseline(writer, settings.epochs, training, validation)
            writer.add_text("zero_deg/metrics", describe_zero(scores), 0)
    print(f"{output} | validation RMSE {validation['rmse_deg']:.5f}°")
    return scores


def describe_zero(scores):
    rows = [
        "### Constant 0° prediction", "",
        "Training error is computed once. The horizontal line aligns with the training epochs.", "",
        "| Dataset | Samples | RMSE (°) | MSE (°²) | Cross-entropy (nats) |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = ("Training (hours)", "Validation (hours)", "Holdout (eligible hours)", "Holdout (all rows)")
    for label, result in zip(labels, scores):
        ce = "+∞" if result["cross_entropy_nats"] == "+inf" else "0"
        rows.append(f"| {label} | {result['n']:,} | {result['rmse_deg']:.6f} | "
                    f"{result['mse_deg2']:.6f} | {ce} |")
    rows.extend(["", "Cross-entropy uses probabilities (1, 0, 0) for 0°, 4°, and 6°. "
                 "Any sample with a true label of 4° or 6° makes cross-entropy positive infinity."])
    return "\n".join(rows)


def run_vane_baseline(settings: baseline.BaselineConfig, *, path=DATA, output=LOGS.parent / "vane_centered"):
    train_hours, val_hours = map(
        ost_preprocessing.eligible_hours, ost_preprocessing.tuning_split(baseline.read_vane_hours(path))
    )
    center = baseline.reference_angle(train_hours)
    model = baseline.VaneBaseline(center)
    metrics, groups = [], []
    with current_run(output) as directory:
        directory.mkdir()
        write_json(directory / "reference.json", dict(
            window_s=baseline.WINDOW_S, reference_deg=center, train_hours=len(train_hours),
            train_operating_rows=train_hours["n_operating"].sum(),
        ))
        for split, hours in (("train", train_hours), ("validation", val_hours), ("test", None)):
            source = path if hours is not None else path.with_name("test.parquet")
            result = model.predict(source, hours)
            result.write_parquet(directory / f"{split}_predictions.parquet")
            if hours is not None:
                row, by_angle = baseline.scores(split, result, center)
                metrics.append(row)
                groups.extend(by_angle)
            del result
        pl.DataFrame(metrics).write_csv(directory / "metrics.csv")
        pl.DataFrame(groups).write_csv(directory / "by_label.csv")
        training, validation = metrics
        with tb.SummaryWriter(log_dir=str(directory / f"{baseline.WINDOW_S}s")) as writer:
            tb.log_baseline(writer, settings.epochs, training, validation)
    print(f"{output} | training reference {center:.6f}°")
    for row in metrics:
        print(f"{row['split']} {row['window_s']}s | RMSE {row['raw_rmse_deg']:.4f}° → {row['rmse_deg']:.4f}°")
    return metrics


# %%
def main():
    import sys

    argv = sys.argv[1:]
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["mlp", *argv]
    parser = argparse.ArgumentParser(description="Run OST experiments and publish their TensorBoard results.")
    sub = parser.add_subparsers(dest="model", required=True)
    p_mlp = sub.add_parser("mlp", help="Train the hourly MLP")
    p_mlp.add_argument("--epochs", type=int, default=config.epochs)
    p_transformer = sub.add_parser("transformer", help="Train sensor-token Transformers")
    defaults = TransformerConfig()
    p_transformer.add_argument("--loss", nargs="+", choices=LOSSES, default=LOSSES)
    p_transformer.add_argument("--seeds", nargs="+", type=int, default=[defaults.seed])
    p_transformer.add_argument("--epochs", type=int, default=defaults.epochs)
    p_transformer.add_argument("--layers", type=int, default=defaults.layers)
    p_transformer.add_argument("--lr", type=float, default=defaults.learning_rate)
    p_transformer.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p_baseline = sub.add_parser("baseline", help="Evaluate a fixed baseline")
    p_baseline.add_argument("--kind", choices=("zero", "vane"), default="zero")
    p_baseline.add_argument("--epochs", type=int, default=100, help="Reference line length")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.model == "mlp":
        run_mlp(replace(config, epochs=args.epochs))
    elif args.model == "transformer":
        settings = replace(defaults, epochs=args.epochs, layers=args.layers,
                           learning_rate=args.lr, batch_size=args.batch_size)
        transformer_experiment(load_datasets(data_path), settings, args.loss, args.seeds)
    else:
        settings = baseline.BaselineConfig(epochs=args.epochs)
        (run_zero_baseline if args.kind == "zero" else run_vane_baseline)(settings)


# %%
if __name__ == "__main__" and tb.in_jupyter_kernel():
    from IPython.display import display

    mlp_settings = replace(config, epochs=100)
    transformer_settings = TransformerConfig(epochs=100, seed=42)
    baseline_settings = baseline.BaselineConfig(epochs=100)

# %%
if __name__ == "__main__" and tb.in_jupyter_kernel():
    mlp_output = LOGS / "mlp_mse"
    run_mlp(mlp_settings, output=mlp_output)
    display(json.loads((mlp_output / "metrics.json").read_text()))
    display(pl.read_csv(mlp_output / "history.csv").tail())
    display(pl.read_csv(mlp_output / "validation.csv").head())

# %%
if __name__ == "__main__" and tb.in_jupyter_kernel():
    transformer_data = load_datasets(data_path)

# %%
if __name__ == "__main__" and tb.in_jupyter_kernel():
    mse_settings = replace(transformer_settings, loss="mse")
    mse_output = log_root / f"{mse_settings.loss}_seed{mse_settings.seed}"
    with current_run(mse_output) as directory:
        mse_metrics = run_transformer(mse_settings, transformer_data, directory)
    display(mse_metrics)
    display(pl.read_csv(mse_output / "history.csv").tail())
    display(pl.read_csv(mse_output / "validation.csv").head())

# %%
if __name__ == "__main__" and tb.in_jupyter_kernel():
    ce_settings = replace(transformer_settings, loss="cross_entropy")
    ce_output = log_root / f"{ce_settings.loss}_seed{ce_settings.seed}"
    with current_run(ce_output) as directory:
        ce_metrics = run_transformer(ce_settings, transformer_data, directory)
    display(ce_metrics)
    display(pl.read_csv(ce_output / "history.csv").tail())
    display(pl.read_csv(ce_output / "validation.csv").head())

# %%
if __name__ == "__main__" and tb.in_jupyter_kernel():
    zero_scores = run_zero_baseline(baseline_settings)
    display(pl.DataFrame(zero_scores))

# %%
if __name__ == "__main__" and tb.in_jupyter_kernel():
    vane_scores = run_vane_baseline(baseline_settings)
    display(pl.DataFrame(vane_scores))

# %%
if __name__ == "__main__" and tb.in_jupyter_kernel():
    view_output = LOGS / "transformer" / "mse_seed42"
    if (view_output / "metrics.json").exists():
        display(json.loads((view_output / "metrics.json").read_text()))
    if (view_output / "metrics.csv").exists():
        display(pl.read_csv(view_output / "metrics.csv"))
    if (view_output / "history.csv").exists():
        display(pl.read_csv(view_output / "history.csv").tail())
    if (view_output / "validation.csv").exists():
        display(pl.read_csv(view_output / "validation.csv").head())
    if (view_output / "validation_predictions.parquet").exists():
        display(pl.scan_parquet(view_output / "validation_predictions.parquet").head().collect())

# %%
if __name__ == "__main__" and not tb.in_jupyter_kernel():
    main()
