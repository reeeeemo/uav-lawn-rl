from matplotlib.collections import LineCollection
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

class DroneLogger:
    def __init__(self, sim_dt: float, save_path: str):
        self.data = {}
        self.sim_dt = sim_dt
        self.save_path = save_path

    def _compute_speeds(self, trajs: list):
        all_speeds = [
            np.linalg.norm(np.diff(t, axis=0), axis=1) / self.sim_dt 
            for t in trajs
        ]
        vmax = max((s.max() for s in all_speeds if len(s)), default=1.0)
        return all_speeds, Normalize(0, vmax)


    def load_data(self, npz: list[str], keys: list[str]):
        """Load all data files for plotting."""
        if len(npz) <= 0:
            return

        self.data = {k: [] for k in keys}
        for n in npz:
            n_data = np.load(n)
            for k in self.data:
                self.data[k].append(n_data[k])

    def _plot_xy(self, traj: list, speed: list, norm: Normalize):
        if not traj:
            return
        fig, ax = plt.subplots(figsize=(10,8))

        for i, (t, spd) in enumerate(zip(traj, speed)):
            pts = t[:, [0, 1]].reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = LineCollection(segs, cmap='viridis', norm=norm, array=spd, linewidth=2)
            ax.add_collection(lc)

            ax.scatter(
                t[0, 0], t[0, 1], c="green", s=60,
                marker='o', label="start" if i == 0 else None, zorder=60
            )
            ax.scatter(
                t[-1, 0], t[-1, 1], c="red", s=60,
                marker='o', label="end" if i == 0 else None, zorder=60
            )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

        fig.colorbar(lc, ax=ax, label="speed (m/s)")
        ax.autoscale()

        plt.tight_layout()
        plt.savefig(f"{self.save_path}/xy_traj.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_xz(self, traj: list, speed: list, norm: Normalize):
        if not traj:
            return
        fig, ax = plt.subplots(figsize=(10,8))

        for i, (t, spd) in enumerate(zip(traj, speed)):
            pts = t[:, [0, 2]].reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = LineCollection(segs, cmap='viridis', norm=norm, array=spd, linewidth=2)
            ax.add_collection(lc)

            ax.scatter(
                t[0, 0], t[0, 2], c="green", s=60,
                marker='o', label="start" if i == 0 else None, zorder=60
            )
            ax.scatter(
                t[-1, 0], t[-1, 2], c="red", s=60,
                marker='o', label="end" if i == 0 else None, zorder=60
            )
        ax.set_xlabel("X north (m)")
        ax.set_ylabel("Z down (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        ax.invert_yaxis()

        fig.colorbar(lc, ax=ax, label="speed (m/s)")
        ax.autoscale()

        plt.tight_layout()
        plt.savefig(f"{self.save_path}/xz_traj.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def log_trajectories(self):
        traj = self.data.get("traj", None)
        if traj is None:
            return

        all_speeds, norm = self._compute_speeds(traj)

        self._plot_xy(traj, all_speeds, norm)
        self._plot_xz(traj, all_speeds, norm)
    
    def log_video(self, polygon, r_max=12.0, stride=5, fps=20):
        """Log video representation of drone navigating a polygon."""
        # get all data
        traj, conf = self.data.get("traj", None), self.data.get("conf", None)
        xe, ye = self.data.get("xe", None), self.data.get("ye", None)
        obstacles = self.data.get("obstacles", None)
        headings = self.data.get("rpy", None)

        if any([i is None for i in [traj, conf, xe, ye, obstacles, headings]]):
            return
        traj, conf, headings = traj[0], conf[0], headings[0]
        xe, ye = xe[0], ye[0]
        obstacles = obstacles[0]

        # setup dot, trail, confidence mesh and bound to index grid
        idx = range(0, len(traj), stride)
        fig, ax = plt.subplots(figsize=(8,6))
        mesh = ax.pcolormesh(xe, ye, conf[0], vmin=0, vmax=1)
        ax.plot(*np.vstack([polygon, polygon[0]]).T, "k-", lw=1)
        
        #ax.scatter(obstacles[:, 0], obstacles[:, 1], c="black", edgecolors="k", s=25, linewidth=0.6, zorder=5)
        for ox, oy in obstacles[np.isfinite(obstacles[:, 0]), :2]:
            ax.add_patch(Circle((ox, oy), 0.5, color="k", zorder=5))
            ax.add_patch(Circle((ox, oy), 0.8, fill=False, ls="--", lw=0.6, ec="r", zorder=5))
        
        dot, = ax.plot([], [], "ro", ms=8)
        trail, = ax.plot([], [], "r-", lw=1, alpha=0.5)
        fig.colorbar(mesh, ax=ax, label="confidence (1-P)")
        
        ax.set_aspect("equal")
        ax.set_xlim(min(polygon[:, 0].min(), traj[:, 0].min()) - r_max, max(polygon[:, 0].max(), traj[:, 0].max()) + r_max)
        ax.set_ylim(min(polygon[:, 1].min(), traj[:, 1].min()) - r_max, max(polygon[:, 1].max(), traj[:, 1].max()) + r_max)
        
        def frame(k):
            """Callback per-frame to animate drone moving and confidence updating."""
            mesh.set_array(conf[k])
            dot.set_data([traj[k, 0]], [traj[k, 1]])
            trail.set_data(traj[:k, 0], traj[:k, 1])
            r, p, y = np.degrees(headings[k])
            ax.set_title(f"step {k}  |  alt {-traj[k, 2]:.1f}m  |  rpy {r:.0f}° {p:.0f}° {y:.0f}°")
            return mesh, dot, trail
        
        anim = FuncAnimation(fig, frame, frames=idx, blit=False)
        anim.save(f"{self.save_path}/survey.gif", writer=PillowWriter(fps=fps))
        plt.close(fig)
    
    def log_conf_map(self, polygon):
        """Plot a map witht all confidence levels of a cell being searched"""
        xe, ye = self.data.get("xe", None), self.data.get("ye", None)
        conf = self.data.get("conf", None)
        if xe is None or ye is None or conf is None:
            return
        
        for i, (x, y, cnf) in enumerate(zip(xe, ye, conf)):
            fig, ax = plt.subplots(figsize=(8,6))
            mesh = ax.pcolormesh(x, y, cnf[-1], vmin=0, vmax=1)
            fig.colorbar(mesh, ax=ax, label="confidence (1-P)")
            ax.fill(*polygon.T, fill=False, edgecolor="k")
            plt.savefig(f"{self.save_path}/conf_map_{i}.jpg", dpi=150)
            plt.close(fig)

    def log_lidar_video(self, polygon, r_max=12.0, stride=5, fps=20):
        """Log a video of the drone's lidar sectors: red where an obstacle is in range, green otherwise."""
        traj, lidars = self.data.get("traj", None), self.data.get("lidars", None)
        obstacles, headings = self.data.get("obstacles", None), self.data.get("rpy", None)
        if any(v is None for v in [traj, lidars, obstacles, headings]):
            return
        traj, lidars, obstacles, headings = traj[0], lidars[0], obstacles[0], headings[0]

        n_sec = lidars.shape[1]
        theta = np.arange(n_sec) * 2 * np.pi / n_sec  # sector centers clockwise

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(*np.vstack([polygon, polygon[0]]).T, "k-", lw=1)
        for ox, oy in obstacles[np.isfinite(obstacles[:, 0]), :2]:
            ax.add_patch(Circle((ox, oy), 0.5, color="k", zorder=5))
            ax.add_patch(Circle((ox, oy), 0.8, fill=False, ls="--", lw=0.6, ec="r", zorder=5))

        beams = LineCollection([], linewidths=0.8, zorder=6)
        ax.add_collection(beams)
        dot, = ax.plot([], [], "ro", ms=8, zorder=7)
        trail, = ax.plot([], [], "r-", lw=1, alpha=0.5)

        ax.set_aspect("equal")
        ax.set_xlim(min(polygon[:, 0].min(), traj[:, 0].min()) - r_max, max(polygon[:, 0].max(), traj[:, 0].max()) + r_max)
        ax.set_ylim(min(polygon[:, 1].min(), traj[:, 1].min()) - r_max, max(polygon[:, 1].max(), traj[:, 1].max()) + r_max)

        red, green = np.array([0.85, 0.1, 0.1, 0.9]), np.array([0.1, 0.65, 0.2, 0.35])

        def frame(k):
            """Callback per-frame to animate drone moving and lidar on obstacles"""
            x, y = traj[k, :2]
            ang = headings[k, 2] + theta
            ends = np.column_stack([x + lidars[k] * np.cos(ang), y + lidars[k] * np.sin(ang)])
            beams.set_segments(np.stack([np.tile([x, y], (n_sec, 1)), ends], axis=1))
            beams.set_color(np.where((lidars[k] < r_max)[:, None], red, green))
            dot.set_data([x], [y])
            trail.set_data(traj[:k, 0], traj[:k, 1])
            ax.set_title(f"step {k}  |  closest {lidars[k].min():.1f} m")
            return beams, dot, trail

        anim = FuncAnimation(fig, frame, frames=range(0, len(traj), stride), blit=False)
        anim.save(f"{self.save_path}/lidar_survey.gif", writer=PillowWriter(fps=fps))
        plt.close(fig)