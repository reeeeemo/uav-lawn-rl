import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

class GradPlotter:
    """Plots data on gradient backflow and weight of parameters.
    
    Parameters
    ----------
    save_path : Path
        path to save all new graphs to
    
    Attributes
    ----------
    data : dict
        all gradient data of label: list_of_layers
    timesteps : list
        list of timesteps where data was gathered
    save_path : Path
        path to save all new graphs to
    """
    def __init__(self, save_path: Path):
        self.data = {}
        self.timesteps = []
        self.save_path = save_path

    def load_data(self, npz: list[str], keys):
        """Load all labelled data in .npz files."""
        if len(npz) <= 0:
            return

        self.timesteps = []
        self.data = {}
        for n in sorted(npz, key=lambda f: int(Path(f).stem.split("_")[-1])):
            self.timesteps.append(int(Path(n).stem.split("_")[-1]))
            for k, v in np.load(n).items():
                s, layer = k.split("__", 1)
                if s in keys:
                    self.data.setdefault(s, {}).setdefault(layer, []).append(v)

    def log_l2(self):
        """Log L2 norm of gradient and size of policy and value functions"""
        # get gradient and size of each weight parameter
        l2_grad = {l: v for l, v in self.data.get("l2_grad", {}).items() if l.endswith("weight")}
        l2_weight = {l: v for l, v in self.data.get("l2_weight", {}).items() if l.endswith("weight")}
        if not l2_grad or not l2_weight:
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for row, (stat, d) in enumerate((("l2_grad", l2_grad), ("l2_weight", l2_weight))):
            for layer, vals in d.items():
                col = 1 if "value_net" in layer else 0
                axes[row, col].plot(self.timesteps, [np.median(v) for v in vals], marker="o", label=layer)
        for ax, title in zip(axes.flat, ("policy grad", "value grad", "policy weight", "value weight")):
            ax.set_title(title)
            ax.set_yscale("log")
            ax.legend(fontsize=7)

        fig.tight_layout()
        fig.savefig(self.save_path / "l2.png")
        

    def log_grad_std(self):
        """Log the std / mean_abs of gradient over all layers in minibatch."""
        # should be pretty even considering its divided by the absolute mean per layer
        std = {l: v for l, v in self.data.get("grad_std", {}).items() if l.endswith("weight")}
        mab = self.data.get("grad_mean_abs")
        if not std or not mab:
            return

        fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
        for layer, stat in std.items():
            col = 1 if "value_net" in layer else 0
            axs[col].plot(self.timesteps, [np.median(s / (m + 1e-12)) for s, m in zip(stat, mab[layer])], marker="o", label=layer)
        for ax, title in zip(axs.flat, ("policy net", "value net")):
            ax.set_title(title)
            ax.legend(fontsize=7)

        fig.tight_layout()
        fig.savefig(self.save_path / "grad_std.png")

    def log_inputs(self):
        """Log average size of input groups."""
        # weights = strong or weak effect on network
        # gradient = how much training is forcing weights to change
        keys = [
            ["in_weight_policy_net", "in_weight_value_net"],
            ["in_grad_policy_net", "in_grad_value_net"]
        ]

        if not all(k in self.data for row in keys for k in row):
            return

        fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for r, row in enumerate(keys):
            for c, key in enumerate(row):
                for group, vals in self.data[key].items():
                    if r == 0:
                        y = [v[-1] for v in vals]  # last minibatch value
                    else:
                        y = [np.median(v) for v in vals]  # every group starts at 1
                    axs[r, c].plot(self.timesteps, y, marker="o", label=group)
                axs[r, c].set_title(key)
                axs[r, c].legend(fontsize=7)
                
                if r == 1:
                    axs[r, c].set_yscale("log")

        fig.tight_layout()
        fig.savefig(self.save_path / "inputs.png")

    def log_std(self):
        """Plot log_std per action"""
        ls = self.data.get("log_std", {}).get("value")
        if ls is None:
            return
        ls = np.stack(ls)

        fig, ax = plt.subplots(1, 1, figsize=(6, 4))
        for i in range(ls.shape[1]):
            ax.plot(self.timesteps, ls[:, i], marker="o", label=f"action {i}")

        ax.set_title("log_std per action")
        ax.legend(fontsize=7)

        fig.tight_layout()
        fig.savefig(self.save_path / "log_std.png")

    def log_update_ratio(self):
        """Log the rate of change per layer after optim and clip across each minibatch."""
        update_ratio = self.data.get("update_ratio", {})
        if not update_ratio:
            return

        fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
        for layer, stat in update_ratio.items():
            col = 1 if "value_net" in layer else 0
            axs[col].plot(self.timesteps, [float(v[0]) for v in stat], marker="o", label=layer)
        for ax, title in zip(axs.flat, ("policy net", "value net")):
            ax.set_title(title)
            ax.set_yscale("log")
            ax.legend(fontsize=7)

        fig.tight_layout()
        fig.savefig(self.save_path / "update_ratio.png")