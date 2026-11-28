"""Display or export the 6D and 9D root-relative skeletons from a Task A NPZ."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--gif", type=Path, help="Save an animated GIF")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()
    with np.load(args.result) as result:
        edges = result["edges"]
        time = result["time_s"] - result["time_s"][0]
        stride = max(1, round(float(result["frequency_hz"]) / 12))
        samples = slice(0, np.searchsorted(time, args.seconds, side="right"), stride)
        time = time[samples]
        poses = [result[f"keypoints_{mode}"][samples] for mode in ("6D", "9D")]
        fps = float(result["frequency_hz"]) / stride
    if not len(time):
        parser.error("--seconds must be non-negative")

    figure, axes = plt.subplots(1, 2, figsize=(8, 4), subplot_kw={"projection": "3d"})
    lines = []
    for ax, mode, color, points in zip(axes, ("6D", "9D"), ("tab:blue", "tab:orange"), poses):
        line = Line3DCollection(points[0, edges], colors=color, linewidths=2.5)
        ax.add_collection3d(line)
        ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), zlim=(-1.2, 1.0), title=mode,
               xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        ax.set_box_aspect((1, 1, 1))
        lines.append(line)
    title = figure.suptitle("")

    def update(frame):
        title.set_text(f"MTwAwinda | root-relative | t = {time[frame]:.2f} s")
        for line, points in zip(lines, poses):
            line.set_segments(points[frame, edges])

    animation = FuncAnimation(figure, update, frames=len(time), interval=1000 / fps)
    if args.gif:
        animation.save(args.gif, writer=PillowWriter(fps=fps), dpi=85)
    else:
        plt.show()


if __name__ == "__main__":
    main()
