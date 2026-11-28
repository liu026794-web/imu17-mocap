"""Plot the errors and magnetic recovery of a saved Task B injection."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from imu17.task_a import PARENTS, SEGMENTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    with np.load(args.result) as data:
        time = data["time_s"]
        dt = time[1] - time[0]
        start = int(data["start_frame"]) * dt
        stop = int(data["stop_frame_exclusive"]) * dt
        selected = data["imu_indices"].astype(int)
        if not len(selected):
            parser.error("select an injection result")
        changed = np.isin(np.arange(len(SEGMENTS)), selected)
        joints = changed[1:] | changed[PARENTS]
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")
        for method in ("6D", "9D", "VQF", "adaptive"):
            axes[0].plot(time, data[f"error_{method}"][:, joints].mean(axis=1), label=method)
        axes[0].set_ylabel("Affected joints (°)")
        axes[0].legend(ncols=4)
        for index in selected:
            line, = axes[1].plot(time, data["weight_adaptive"][:, index], label=SEGMENTS[index])
            axes[1].plot(time, data["weight_instant_recovery"][:, index],
                         linestyle=":", color=line.get_color(), alpha=0.65)
            axes[2].plot(time, data["heading_step_deg_adaptive"][:, index] / dt,
                         color=line.get_color())
        axes[1].set_ylabel("Magnetic confidence")
        axes[1].set_title("Adaptive (solid) and instant recovery (dotted)", loc="left", fontsize=10)
        axes[1].legend(ncols=min(len(selected), 3))
        axes[2].set(ylabel="Yaw correction (°/s)", xlabel="Time from trial start (s)")
        for ax in axes:
            ax.axvspan(start, stop, color="0.8", alpha=0.35, linewidth=0)
            ax.set_xlim(max(time[0], start - 3), min(time[-1], stop + 5))
            ax.grid(alpha=0.25)
        fig.savefig(args.figure, dpi=150)


if __name__ == "__main__":
    main()
