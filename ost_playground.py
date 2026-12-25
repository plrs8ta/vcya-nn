# %%
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

log_dir = "runs/ost_playground"

from itertools import accumulate

import polars as pl
# %%
train_ori_data = pl.read_parquet('data/ost/train.parquet')
test_ori_data = pl.read_parquet('data/ost/test.parquet')

# %%
train_ori_data1 = train_ori_data if train_ori_data["datetime"].is_sorted() else train_ori_data.sort("datetime")
# %%
train_ori_data2 = (
    train_ori_data1
    .with_row_index("_row")
    .with_columns(pl.col("datetime").dt.truncate("1h").alias("_hour"))
    .with_columns(
        pl.col("_hour").rle_id().alias("_segment"),
        pl.when(pl.col("_hour").ne_missing(pl.col("_hour").shift(1)))
        .then(pl.col("datetime")).otherwise(None).forward_fill().alias("_segment_start"),
    )
    .with_columns(
        pl.concat_str(pl.lit("train_"), pl.col("_row").cast(pl.String).str.pad_start(8, "0"))
        .alias("row_id"),
        pl.concat_str(pl.lit("train_seg_"), pl.col("_segment").cast(pl.String).str.pad_start(5, "0"))
        .alias("segment_id"),
        (((pl.col("datetime") - pl.col("_segment_start")).dt.total_nanoseconds() + 500_000_000)
         // 1_000_000_000).alias("segment_time"),
    )
    .select(*test_ori_data.columns, "yaw_offset")
)
# %%
SENSOR_COLUMNS = [
    column for column in test_ori_data.columns
    if column not in ("row_id", "segment_id", "segment_time")
]
feature_mins = train_ori_data2.select(pl.col(SENSOR_COLUMNS).min()).row(0)
feature_maxs = train_ori_data2.select(pl.col(SENSOR_COLUMNS).max()).row(0)
feature_spans = tuple(
    maximum - minimum if maximum > minimum else 1.0
    for minimum, maximum in zip(feature_mins, feature_maxs)
)
train_ori_data3 = train_ori_data2.with_columns(
    [
        ((pl.col(column) - minimum) / span).alias(column)
        for column, minimum, span in zip(SENSOR_COLUMNS, feature_mins, feature_spans)
    ]
)
# %%
VALIDATION_FRACTION = 0.25
RANDOM_SEED = 42

segment_ids = train_ori_data2["segment_id"].unique(maintain_order=True)
validation_segment_ids = segment_ids.sample(fraction=VALIDATION_FRACTION, seed=RANDOM_SEED)
is_validation = pl.col("segment_id").is_in(validation_segment_ids.implode())

train_by_train_data = train_ori_data3.filter(~is_validation)
test_by_train_data = train_ori_data3.filter(is_validation)
# %%
class SegmentDataset(Dataset):
    def __init__(self, data, feature_columns):
        self.data = data
        self.feature_columns = feature_columns
        runs = data["segment_id"].rle().struct.unnest()
        self.segment_ids = runs["value"].to_list()
        if None in self.segment_ids or len(set(self.segment_ids)) != len(self.segment_ids):
            raise ValueError("Each segment_id must be non-null and occupy one contiguous block.")
        lengths = runs["len"].to_list()
        self.ranges = list(zip(accumulate(lengths, initial=0), lengths))

    def __len__(self):
        return len(self.ranges)

    def __getitem__(self, index):
        start, length = self.ranges[index]
        segment = self.data.slice(start, length)
        x = segment.select(self.feature_columns).to_torch(dtype=pl.Float32)
        y = segment.select("yaw_offset").to_torch(dtype=pl.Float32)
        return x, y


train_by_train_dataloader = DataLoader(
    SegmentDataset(train_by_train_data, SENSOR_COLUMNS),
    batch_size=None,
    shuffle=True,   # do not consider the time serias continuety relationship fo this train dataloader
    generator=torch.Generator().manual_seed(RANDOM_SEED),
)
test_by_train_dataloader = DataLoader(
    SegmentDataset(test_by_train_data, SENSOR_COLUMNS),
    batch_size=None,
    shuffle=False,
)

# %%
class MLPModle(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(9, 36), 
            nn.ReLU(), 
            nn.Linear(36, 1)
        )
    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits        
        
# %%
model = MLPModle()
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters())

# %%
writer = SummaryWriter(log_dir)
writer.add_graph(model, torch.zeros(60*60, 9, dtype=torch.float32))
writer.flush()

# %%
def train(model, loss_fn, optimizer, train_dataloader):
    num_batch = len(train_dataloader)
    model.train()
    total_loss = 0.0

    for batch, (X, y) in enumerate(train_dataloader):
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.mean().item()

    return total_loss / num_batch


def test(model, loss_fn, test_dataloader):
    model.eval()
    test_loss = 0

    num_batchs = len(test_dataloader)
    
    with torch.no_grad():
        for X, y in test_dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()

    return test_loss / num_batchs

# %%
epochs = 6
running_loss = 0
epoch_count = 0
for epoch in range(epochs):
    epoch_count += 1
    running_loss += train(model, loss_fn, optimizer, train_by_train_dataloader)
    writer.add_scalar("training loss", running_loss/epoch_count, epoch_count)

# %%
with torch.no_grad():
    test_loss = test(model, loss_fn, test_by_train_dataloader)
    writer.add_scalar("test lossing", test_loss)

# %%
