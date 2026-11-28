"""Plot Task C trajectories or animate the translated CIP skeleton."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from imu17.task_c import FEET


def trajectory(data, destination):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    cip = "root_ref" in data
    names = ("root_ref", "aligned_free", "aligned_contact") if cip else ("reference", "free", "zupt")
    reference, free, contact = (data[name] for name in names)
    for ax, points, title in zip(axes, (free, contact), ("No contact constraint", "Contact constraint")):
        ax.plot(*reference[:, :2].T, color="0.25", linestyle="--", label="Xsens reference" if cip else "Vicon")
        ax.plot(*points[:, :2].T, label="Estimated path")
        ax.scatter(*points[0, :2], marker="o", s=25, color="tab:green", label="Start")
        ax.set(xlabel="X (m)", ylabel="Y (m)", title=title, aspect="equal")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    fig.savefig(destination, dpi=150)


def animate(data, destination, start, seconds):
    root, active, edges = data["root_contact"], data["active"], data["edges"]
    time = data["seconds"]
    frequency = float(data["frequency"])
    stride = max(1, round(frequency / 12))
    indices = np.flatnonzero((time >= start) & (time < start + seconds))[::stride]
    if not len(indices):
        raise ValueError("The requested animation range contains no frames")
    points = data["keypoints"][indices] + root[indices, None]
    fig = plt.figure(figsize=(6, 5), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    segments = Line3DCollection(points[0, edges], color="tab:blue", linewidth=2.8)
    ax.add_collection3d(segments)
    foot, = ax.plot([], [], [], marker="o", color="tab:orange", linestyle="", label="Active anchor")
    path, = ax.plot([], [], [], color="0.4", linewidth=1, label="Estimated pelvis path")
    horizontal = points[:, :, :2].reshape(-1, 2)
    center = (horizontal.max(axis=0) + horizontal.min(axis=0)) / 2
    extent = max(np.ptp(horizontal, axis=0).max() / 2 + 0.1, 0.85)
    z_low, z_high = points[:, :, 2].min()-0.12, points[:, :, 2].max()+0.12
    ax.set(xlim=(center[0]-extent, center[0]+extent), ylim=(center[1]-extent, center[1]+extent),
           zlim=(z_low, z_high), xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    ax.set_box_aspect((2*extent, 2*extent, z_high-z_low))
    ax.legend(loc="upper left")

    def update(idx):
        frame = points[idx]
        index = indices[idx]
        segments.set_segments(frame[edges])
        side = active[index]
        foot.set_data_3d(*frame[[FEET[side]]].T if side >= 0 else ([], [], []))
        path.set_data_3d(*root[indices[0]:index+1].T)
        ax.set_title(f"17-IMU contact-constrained skeleton | {time[index]:.2f} s")

    animation = FuncAnimation(fig, update, frames=len(indices))
    animation.save(destination, writer=PillowWriter(fps=frequency/stride), dpi=105)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=8)
    args = parser.parse_args()
    with np.load(args.result) as data:
        if args.destination.suffix.lower() == ".gif":
            animate(data, args.destination, args.start, args.seconds)
        else:
            trajectory(data, args.destination)


if __name__ == "__main__":
    main()
