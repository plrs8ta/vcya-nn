# %%
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from vcya_nn import feature, tensorboard as tb
from vcya_nn.model import ModelConfig, NeuralNetwork
from vcya_nn.train import test, train

project_root = Path(feature.__file__).resolve().parents[2]
data_path = project_root / "data/ost/train.parquet"
log_root = project_root / "runs/ost_torch/tensorboard/quickstart"


# %%
if __name__ == "__main__":
    training_data, validation_data = feature.load_datasets(data_path)
    print(f"Training windows: {len(training_data):,}, validation windows: {len(validation_data):,}")


# %%
config = ModelConfig(
    n_layer=1,
    n_units=16,
    unified_nonlinear=nn.Tanh(),
    n_features=len(feature.FEATURES),
    n_outputs=1,
    learning_rate=0.001,
    batch_size=64,
    epochs=5,
    seed=42,
)


# %%
def make_dataloaders(training_data, validation_data, batch_size):
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    validation_dataloader = DataLoader(validation_data, batch_size=batch_size)
    return train_dataloader, validation_dataloader


if __name__ == "__main__":
    train_dataloader, validation_dataloader = make_dataloaders(training_data, validation_data, config.batch_size)
    X_batch, y_batch = next(iter(train_dataloader))
    print(f"Training batches per epoch: {len(train_dataloader)}")
    print(f"X shape: {X_batch.shape}, y shape: {y_batch.shape}")


# %%
def setup(config):
    model = NeuralNetwork(config)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    return model, loss_fn, optimizer


if __name__ == "__main__":
    model, loss_fn, optimizer = setup(config)
    print(model)


# %%
def fit(train_dataloader, validation_dataloader, model, loss_fn, optimizer):
    config = model.config
    _, y_train = train_dataloader.dataset.tensors
    _, y_val = validation_dataloader.dataset.tensors
    train_mean = y_train.mean()
    val_mean = y_val.mean()
    train_baseline_mse = loss_fn(train_mean.expand_as(y_train), y_train).item()
    val_baseline_mse = loss_fn(val_mean.expand_as(y_val), y_val).item()
    print(f"Training mean baseline: {train_mean.item():.3f}°, MSE: {train_baseline_mse:.4f}")
    print(f"Validation mean baseline: {val_mean.item():.3f}°, MSE: {val_baseline_mse:.4f}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = log_root / f"{stamp}_layers{config.n_layer}_units{config.n_units}"
    with tb.SummaryWriter(log_dir=str(run_dir)) as writer:
        for epoch in range(1, config.epochs + 1):
            print(f"Epoch {epoch}/{config.epochs}")
            train_loss = train(train_dataloader, model, loss_fn, optimizer)
            val_loss = test(validation_dataloader, model, loss_fn)
            print(f"Training MSE: {train_loss:.4f}, validation MSE: {val_loss:.4f}\n")

            tb.log_epoch(writer, epoch, train_loss, val_loss, train_baseline_mse, val_baseline_mse)
        tb.log_hparams(writer, config, val_loss)

    model_path = run_dir / "model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model weights saved to {model_path}")
    return model_path


if __name__ == "__main__":
    model_path = fit(train_dataloader, validation_dataloader, model, loss_fn, optimizer)


# %%
def load_model(config, model_path):
    model = NeuralNetwork(config)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    return model


if __name__ == "__main__":
    loaded_model = load_model(config, model_path)


# %%
if __name__ == "__main__":
    x, y = validation_data[0]
    with torch.no_grad():
        pred = loaded_model(x)
    print(f"First validation window - predicted yaw offset: {pred.item():.3f}°, actual: {y.item():.3f}°")


# %%
def main() -> None:
    training_data, validation_data = feature.load_datasets(data_path)
    train_dataloader, validation_dataloader = make_dataloaders(training_data, validation_data, config.batch_size)
    model, loss_fn, optimizer = setup(config)
    fit(train_dataloader, validation_dataloader, model, loss_fn, optimizer)


# %%
if __name__ == "__main__" and tb.in_jupyter_kernel():
    tensorboard_url = tb.show_tensorboard(log_root)
