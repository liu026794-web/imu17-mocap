"""Plot the errors and magnetic recovery of a saved Task B injection."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from imu17.task_a import PARENTS, SEGMENTS


def plot_recovery_diagnostics(data, figure, imu):
    time = data["time_s"]
    dt = time[1] - time[0]
    stop = int(data["stop_frame_exclusive"]) * dt
    sample = (time >= stop - 1) & (time < stop + 4)
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(8, 9), layout="constrained")
    for ax, (field, scale) in zip(axes, (
            ("direction_error_deg", 1), ("norm_error", 100),
            ("target", 1), ("weight", 1), ("heading_step_deg", 1 / dt))):
        ax.plot(time[sample] - stop, data[f"{field}_adaptive_local_ref"][sample, imu] * scale)
    axes[0].set_title(f"{SEGMENTS[imu]} | Adaptive magnetic recovery")
    for ax, ylabel in zip(axes, ("Direction (°)", "Norm error (%)", "Target", "Weight", "Yaw rate (°/s)")):
        ax.set_ylabel(ylabel)
        ax.axvspan(-1, 0, color="0.85")
        ax.grid(alpha=0.25)
    for ax, limits in ((axes[0], (12, 32)), (axes[1], (10, 25))):
        for limit in limits:
            ax.axhline(limit, color="0.4", linewidth=0.8, linestyle=":")
    axes[-1].set(xlabel="Seconds since disturbance ended", xlim=(-1, 4))
    fig.savefig(figure, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--imu", choices=SEGMENTS, help="Plot diagnostics for one selected IMU")
    args = parser.parse_args()
    with np.load(args.result) as data:
        time = data["time_s"]
        dt = time[1] - time[0]
        start = int(data["start_frame"]) * dt
        stop = int(data["stop_frame_exclusive"]) * dt
        selected = data["imu_indices"].astype(int)
        if not len(selected):
            parser.error("select an injection result")
        if "error_adaptive_local_ref" not in data:
            parser.error("result lacks the final adaptive method; rerun imu17.task_b")
        if args.imu:
            imu = SEGMENTS.index(args.imu)
            if imu not in selected:
                parser.error("select a disturbed IMU from this result")
            plot_recovery_diagnostics(data, args.figure, imu)
            return
        changed = np.isin(np.arange(len(SEGMENTS)), selected)
        joints = changed[1:] | changed[PARENTS]
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")
        for method in ("6D", "9D", "VQF", "Fusion", "adaptive_local_ref"):
            key = f"error_{method}"
            if key in data:
                label = "Adaptive" if method == "adaptive_local_ref" else method
                axes[0].plot(time, data[key][:, joints].mean(axis=1), label=label)
        axes[0].set_ylabel("Affected joints (°)")
        axes[0].legend(ncols=3)
        for index, style in zip(selected, ("-", "--", "-.", ":")):
            line, = axes[1].plot(time, data["weight_adaptive_local_ref"][:, index],
                                 linestyle=style, label=SEGMENTS[index])
            axes[2].plot(time, data["heading_step_deg_adaptive_local_ref"][:, index] / dt,
                         color=line.get_color(), linestyle=style, label=SEGMENTS[index])
        axes[1].set_ylabel("Magnetic confidence")
        axes[1].set_title("Adaptive magnetic confidence", loc="left", fontsize=10)
        axes[1].legend(ncols=min(len(selected), 3))
        axes[2].set(ylabel="Yaw correction (°/s)", xlabel="Time from trial start (s)")
        axes[2].legend(ncols=min(len(selected), 3))
        for ax in axes:
            ax.axvspan(start, stop, color="0.8", alpha=0.35, linewidth=0)
            ax.set_xlim(max(time[0], start - 3), min(time[-1], stop + 5))
            ax.grid(alpha=0.25)
        fig.savefig(args.figure, dpi=150)


if __name__ == "__main__":
    main()
