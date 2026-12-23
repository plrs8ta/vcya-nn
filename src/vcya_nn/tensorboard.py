# %%
import os
import shutil
import sys
import sysconfig
from html import escape
from pathlib import Path

import vcya_nn

package_dir = Path(vcya_nn.__file__).resolve().parent
original_path = sys.path
try:
    sys.path = [p for p in original_path if Path(p).resolve() != package_dir]
    from torch.utils.tensorboard import SummaryWriter
finally:
    sys.path = original_path


# %%
def log_epoch(writer: SummaryWriter, epoch, train_rmse, loss_name, loss):
    train_mse = loss if loss_name == "mse" else train_rmse**2
    writer.add_scalar("epoch/train_rmse", train_rmse, epoch)
    writer.add_scalar("epoch/train_mse", train_mse, epoch)
    if loss_name == "cross_entropy":
        writer.add_scalar("epoch/train_cross_entropy", loss, epoch)


def hparams(config):
    values = vars(config).copy()
    if "unified_nonlinear" in values:
        values["unified_nonlinear"] = type(config.unified_nonlinear).__name__
    return values


def log_final(writer: SummaryWriter, epoch, validation_rmse, config=None):
    metrics = {"final/validation_rmse": validation_rmse, "final/validation_mse": validation_rmse**2}
    if config is None:
        for tag, value in metrics.items():
            writer.add_scalar(tag, value, epoch)
    else:
        writer.add_hparams(hparams(config), metrics, run_name=".", global_step=epoch)


def log_baseline(writer: SummaryWriter, epochs, training, validation):
    for epoch in range(1, epochs + 1):
        log_epoch(writer, epoch, training["rmse_deg"], "mse", training["mse_deg2"])
    log_final(writer, epochs, validation["rmse_deg"])


# %%
def log_attention(writer: SummaryWriter, weights, hour, epoch, *, sensors, layer):
    from matplotlib.figure import Figure

    ticks = range(weights.size(-1))
    for head, matrix in enumerate(weights, start=1):
        fig = Figure(figsize=(7, 6), layout="constrained")
        ax = fig.subplots()
        image = ax.imshow(matrix, vmin=0, vmax=weights.max().item(), cmap="viridis")
        ax.set_xticks(ticks, sensors, rotation=40, ha="right")
        ax.set_yticks(ticks, sensors)
        ax.set(xlabel="Key sensor", ylabel="Query sensor",
               title=f"Layer {layer} · Head {head} · {hour:%Y-%m-%d %H:%M} UTC")
        fig.colorbar(image, ax=ax, label="Attention weight")
        writer.add_figure(f"attention/layer_{layer}/head_{head}", fig, epoch)


# %%
def in_jupyter_kernel() -> bool:
    ipython = sys.modules.get("IPython")
    return ipython is not None and getattr(ipython.get_ipython(), "kernel", None) is not None


def show_tensorboard(log_root: Path) -> str:
    from IPython.display import HTML, IFrame, display
    from tensorboard import manager

    log_root = log_root.resolve()
    log_root.mkdir(parents=True, exist_ok=True)
    binary = shutil.which("tensorboard", path=sysconfig.get_path("scripts"))
    if binary:
        os.environ.setdefault("TENSORBOARD_BINARY", binary)
    result = manager.start(["--logdir", str(log_root), "--host", "127.0.0.1", "--reload_interval", "2"])
    if not isinstance(result, (manager.StartLaunched, manager.StartReused)):
        reason = getattr(result, "stderr", None) or getattr(result, "os_error", None) or str(result)
        raise RuntimeError(f"Failed to start TensorBoard: {reason}")

    port = result.info.port
    url = os.environ.get("TENSORBOARD_PROXY_URL", "http://127.0.0.1:%PORT%/").replace("%PORT%", str(port))
    display(HTML(f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener">Open TensorBoard</a>'
                 f' · Port {port}'))
    display(IFrame(src=url, width="100%", height=720))
    return url
