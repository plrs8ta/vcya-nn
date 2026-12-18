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
def log_epoch(writer: SummaryWriter, epoch, train_loss, val_loss, train_baseline_mse, val_baseline_mse):
    train_tag = "epoch/train_mse"
    validation_tag = "epoch/validation_mse"
    writer.add_scalar(train_tag, train_loss, epoch)
    writer.add_scalars(train_tag, {"train_mean_baseline": train_baseline_mse}, epoch)
    writer.add_scalar(validation_tag, val_loss, epoch)
    writer.add_scalars(validation_tag, {"validation_mean_baseline": val_baseline_mse}, epoch)
    writer.flush()


def log_hparams(writer: SummaryWriter, config, val_loss):
    hparams = vars(config).copy()
    hparams["unified_nonlinear"] = type(config.unified_nonlinear).__name__
    writer.add_hparams(
        hparams, {"final/validation_mse": val_loss}, run_name=".", global_step=config.epochs
    )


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
