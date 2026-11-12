import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

class GradPlotter:
    def __init__(self, save_path: Path):
        self.data = {}
        self.timesteps = []
        self.save_path = save_path

    def load_data(self, npz: list[str], keys):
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
        

    def log_grad(self):
        pass

    def log_inputs(self):
        pass

    def log_std(self):
        pass