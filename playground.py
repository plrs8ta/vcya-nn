# %%
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets
from torchvision.transforms import v2
# %%
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)
# %%
batch_size = 64
train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)
# %%
class NeralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512), 
            nn.ReLU(), 
            nn.Linear(512, 512), 
            nn.ReLU(), 
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

# %%
model = NeralNetwork()
# %%
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters())
# %%
def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        if batch%100 == 0:
            loss, current = loss.item(), (batch+1)*len(X)
            print(f"loss: {loss:>7f}    [{current:>5d}/{size:>5d}]")
        
# %%
def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1)==y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")        
# %%
# epochs = 5
# for t in range(epochs):
#     print(f"Epoch {t+1}\n--------")
#     train(train_dataloader, model, loss_fn, optimizer)
#     test(test_dataloader, model, loss_fn)
# print("Done!")
# %%
torch.save(model, 'model.pth')
print("Saved Pytorch Model to model.pth")
# %%
model = torch.load('model.pth', weights_only=False)
# %%
classes = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

model.eval()
x, y = test_data[0][0], test_data[0][1]
with torch.no_grad():
    pred = model(x)
    predicted, actual = classes[pred[0].argmax(0)], classes[y]
    print(f'Predicted: "{predicted}", Actual: "{actual}"')
# %%
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

log_dir = "runs/playground_0"
writer = SummaryWriter(log_dir)

# %%
dataiter = iter(train_dataloader)
images, labels = next(dataiter)

img_grid = torchvision.utils.make_grid(images[:4], nrow=4)
writer.add_image("four_fashion_mnist_images", img_grid)
# %%
writer.add_graph(model, images)
writer.flush()
# %%
def select_n_random(data, labels, n=100):
    perm = torch.randperm(len(data))[:n]
    return data[perm], labels[perm]


samples, targets = select_n_random(training_data.data, training_data.targets)
class_labels = [classes[label] for label in targets]
features = samples.view(-1, 28 * 28)
writer.add_embedding(features, metadata=class_labels, label_img=samples.unsqueeze(1))
writer.close()

# %%
def images_to_probs(model, images):
    with torch.no_grad():
        output = model(images)
        probs, preds = F.softmax(output, dim=1).max(dim=1)
    return preds, probs


def plot_classes_preds(model, images, labels):
    preds, probs = images_to_probs(model, images[:4])
    fig = plt.figure(figsize=(12, 3.6), layout="compressed")
    for idx in range(len(preds)):
        ax = fig.add_subplot(1, 4, idx + 1, xticks=[], yticks=[])
        ax.imshow(images[idx].squeeze(0), cmap="gray", vmin=0, vmax=1)
        ax.set_title(
            f"{classes[preds[idx]]}, {probs[idx]:.1%}\n(label: {classes[labels[idx]]})",
            color="green" if preds[idx] == labels[idx] else "red",
        )
    return fig

# %%
optimizer = torch.optim.SGD(model.parameters())
log_interval = 100
global_step = 0

# %%
model.train()
writer = SummaryWriter(log_dir)
for epoch in range(1):
    running_loss = 0.0
    batch_count = 0

    for i, (inputs, labels) in enumerate(train_dataloader, 1):
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        global_step += 1
        running_loss += loss.item()
        batch_count += 1
        if batch_count == log_interval or i == len(train_dataloader):
            writer.add_scalar("training loss", running_loss / batch_count, global_step)
            writer.add_figure(
                "predictions vs. actuals",
                plot_classes_preds(model, inputs, labels),
                global_step=global_step,
            )
            writer.flush()
            running_loss = 0.0
            batch_count = 0

writer.close()
print("Finished Training")
# %%
class_probs = []
class_label = []
with torch.no_grad():
    for data in test_dataloader:
        images, labels = data
        output = model(images)
        class_probs_batch = [F.softmax(el, dim=0) for el in output]

        class_probs.append(class_probs_batch)
        class_label.append(labels)

test_probs = torch.cat([torch.stack(batch) for batch in class_probs])
test_label = torch.cat(class_label)

def add_pr_curve_tensorboard(class_index, test_probs, test_label, global_step=0):
    tensorboard_truth = test_label == class_index
    tensorboard_probs = test_probs[:, class_index]

    writer.add_pr_curve(classes[class_index],
                        tensorboard_truth,
                        tensorboard_probs,
                        global_step=global_step)
    writer.close()

for i in range(len(classes)):
    add_pr_curve_tensorboard(i, test_probs, test_label)

# %%
# %load_ext tensorboard
# %tensorboard --logdir runs
