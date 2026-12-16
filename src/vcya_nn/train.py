# %%
import torch
from torch.utils.data import DataLoader

from vcya_nn.model import NeuralNetwork


# %%
def train(dataloader: DataLoader, model: NeuralNetwork, loss_fn, optimizer) -> float:
    size = len(dataloader.dataset)
    model.train()
    current = 0
    total_loss = 0.0
    for batch, (X, y) in enumerate(dataloader):
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item() * len(X)
        current += len(X)
        if batch % 100 == 0 or current == size:
            print(f"loss: {loss.item():>7f}  [{current:>5d}/{size:>5d}]")

    return total_loss / size


# %%
def test(dataloader: DataLoader, model: NeuralNetwork, loss_fn) -> float:
    size = len(dataloader.dataset)
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item() * len(X)

    return test_loss / size
