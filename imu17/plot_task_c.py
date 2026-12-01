"""Plot Task C trajectories or animate the translated CIP skeleton."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial.transform import Rotation

from imu17.task_c import FEET


CONTACT_VARIANTS = (
    ("coast_hysteresis", "Hysteresis", "tab:green", ":"),
    ("coast_window", "Stance velocity average", "tab:brown", "--"),
    ("coast_refined", "Hysteresis + velocity average", "tab:red", "-."),
)


def trajectory(data, destination):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    cip = "root_ref" in data
    names = ("root_ref", "aligned_free", "aligned_contact") if cip else ("reference", "free", "zupt")
    reference, free, contact = (data[name] for name in names)
    for ax in axes:
        ax.plot(*reference[:, :2].T, color="0.25", linestyle="--",
                label="Xsens reference" if cip else "Vicon")
        ax.scatter(*reference[0, :2], marker="o", s=25, color="tab:green", label="Start")
        ax.set(xlabel="X (m)", ylabel="Y (m)", aspect="equal")
        ax.grid(alpha=0.3)
    if cip:
        constrained = contact[:, :2]
        label = "Foot contact constraint"
        if "aligned_coast" in data:
            constrained = data["aligned_coast"][:, :2]
            coast_seconds = float(data.get("coast_seconds", 0.15))
            label = f"Foot contact + {coast_seconds:g} s XY coasting"
        zupt = data["aligned_zupt"][:, :2] if "aligned_zupt" in data else None
        foot_free = data["aligned_foot_free"][:, :2] if "aligned_foot_free" in data else None
        refinements = [(data[f"aligned_{mode}"][:, :2], name, color, style)
                       for mode, name, color, style in CONTACT_VARIANTS if f"aligned_{mode}" in data]
        for ax, title in zip(axes, ("Full trajectories", "Zoom around the reference route")):
            ax.plot(*free[:, :2].T, color="tab:orange", label="No contact constraint")
            ax.plot(*constrained.T, color="tab:blue", label=label)
            if zupt is not None:
                ax.plot(*zupt.T, color="tab:purple", label="Dual-foot ZUPT")
            if foot_free is not None:
                ax.plot(*foot_free.T, color="tab:red", linestyle="--", label="Dual-foot integration, ZUPT off")
            for track, name, color, style in refinements:
                ax.plot(*track.T, color=color, ls=style, label=name)
            ax.set_title(title)
        local = np.vstack((reference[:, :2], constrained, *(track for track, *_ in refinements)))
        if zupt is not None:
            local = np.vstack((local, zupt))
        margin = np.maximum(0.08 * np.ptp(local, axis=0), 0.05)
        low, high = local.min(axis=0) - margin, local.max(axis=0) + margin
        axes[1].set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
    else:
        for ax, points, title in zip(axes, (free, contact), ("No contact constraint", "Contact constraint")):
            ax.plot(*points[:, :2].T, label="Estimated path", color="tab:blue")
            ax.set_title(title)
    if cip and (zupt is not None or refinements):
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8)
        if refinements:
            fig.set_figheight(4.6)
            fig.get_layout_engine().set(h_pad=0.10)
    else:
        for ax in (axes[1:] if cip else axes):
            ax.legend(loc="best", fontsize=8)
    fig.savefig(destination, dpi=150)


def contact_detail(data, destination, start, stop):
    """Use the commercial reference only to diagnose already estimated tracks."""
    ref = data["root_ref"][:, :2]
    n = len(ref)
    time = data["seconds"][:n]
    window = (time >= start) & (time <= stop)
    if not window.any():
        raise ValueError("The requested contact range has no paired frames")
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 6.5), layout="constrained")
    for level, key in enumerate(("contact", "contact_hysteresis")):
        for side in range(2):
            mask = data[key][:n, side] & window
            axes[0].plot(time[mask], np.full(mask.sum(), level * 2 + side), "|", color=f"C{side}", ms=8)
    axes[0].set_yticks(range(4), ("Orig. R", "Orig. L", "Hyst. R", "Hyst. L"))
    for mode, name, color in (("active", "Original anchor", "tab:blue"),
                               ("active_coast_hysteresis", "Hysteresis anchor", "tab:green")):
        active = data[mode][:n]
        axes[1].step(time[window], active[window], where="post", label=name, color=color, alpha=.75)
        change = window & (active >= 0) & (active != np.r_[active[0], active[:-1]])
        axes[1].scatter(time[change], active[change], color=color, s=15, zorder=3)
    axes[1].set_yticks([-1, 0, 1], ["No anchor", "Right", "Left"])
    axes[1].legend(loc="upper right", fontsize=8)
    for mode, label, color, style in (("coast", "Original", "tab:blue", "-"), *CONTACT_VARIANTS):
        err = np.linalg.norm(data[f"aligned_{mode}"][:, :2] - ref, axis=1)
        axes[2].plot(time[window], err[window], label=label, color=color, ls=style)
    axes[2].set(ylabel="Pelvis XY error (m)", xlabel="Time after calibration (s)", xlim=(start, stop))
    axes[2].legend(ncol=2, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.22)
    fig.savefig(destination, dpi=150)


def pyshoe_windows(data, destination):
    reference = data["reference"][:, :2]
    tracks = (data["zupt"][:, :2], data["zupt_window"][:, :2])
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9, 4), layout="constrained")
    windows = (0.08, float(data["window_seconds"]))
    for ax, track, seconds in zip(axes, tracks, windows):
        rmse = np.sqrt(np.mean(np.sum((track - reference)**2, axis=1)))
        ax.plot(*reference.T, "--", color="0.25", label="Vicon reference")
        ax.plot(*track.T, color="tab:blue", label="ZUPT foot trajectory")
        ax.set(xlabel="X (m)", aspect="equal", title=f"{seconds:g} s window | XY RMSE {rmse:.3f} m")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Y (m)")
    axes[0].legend(fontsize=8)
    fig.savefig(destination, dpi=150)


def zupt_handoffs(data, destination):
    """Compare frame-to-frame jumps around the direct switch with the largest XY foot disagreement."""
    reference = data["root_ref"]
    n = len(reference)
    active, time = data["active"][:n], data["seconds"][:n]
    switches = np.flatnonzero((active[:-1] >= 0) & (active[1:] >= 0)
                              & (active[:-1] != active[1:])) + 1
    if not len(switches):
        raise ValueError("The trial contains no direct foot switches")
    candidates = data["zupt_foot_positions"][:n] - data["keypoints"][:n, FEET]
    gap = np.linalg.norm(candidates[switches, 0, :2] - candidates[switches, 1, :2], axis=1)
    frame = switches[np.argmax(gap)]
    window = np.abs(time - time[frame]) <= 1
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), layout="constrained", sharex=True)
    baseline = (("aligned_coast", "Foot contact + XY coasting") if "aligned_coast" in data
                else ("aligned_contact", "Foot contact constraint"))
    for key, label, color in ((*baseline, "tab:blue"),
                              ("aligned_zupt", "Dual-foot ZUPT", "tab:purple")):
        root = data[key][:, :2]
        axes[0].plot(time[window], np.linalg.norm(root - reference[:, :2], axis=1)[window],
                     color=color, label=label)
        displacement = np.r_[0, np.linalg.norm(np.diff(root, axis=0), axis=1)]
        axes[1].plot(time[window], displacement[window] * 100, color=color)
    axes[0].set(ylabel="Pelvis XY error (m)", title=f"Direct foot switch | XY observation gap {gap.max():.2f} m")
    axes[1].set(ylabel="XY step per frame (cm)", xlabel="Time after calibration (s)")
    axes[0].legend()
    for ax in axes:
        ax.axvline(time[frame], color="0.4", ls="--")
        ax.grid(alpha=0.25)
    fig.savefig(destination, dpi=150)


def height_comparison(data, destination, time_range=None):
    n = len(data["root_ref"])
    time, active = data["seconds"][:n], data["active"][:n]
    changes = np.flatnonzero((active[1:] >= 0) & (active[1:] != active[:-1])) + 1
    fig, (height, ankle, stance) = plt.subplots(
        3, 1, sharex=True, figsize=(10, 6.5), layout="constrained",
        gridspec_kw={"height_ratios": [2, 2, 1]},
    )
    height.plot(time, data["root_ref"][:, 2], color="0.25", linestyle="--", label="Xsens reference")
    height.plot(time, data["root_fixed"][:n, 2], color="0.55", linestyle=":", label="Fixed root")
    offsets = data["keypoints"][:n, FEET, 2]
    ankle_targets = data["level_ankle_z"]
    for mode, label, color in (("contact", "Contact", "tab:orange"),
                               ("level", "Level-ground feedback", "tab:blue"),
                               ("damped", "Level-ground with Z damping", "tab:purple")):
        if f"root_{mode}" not in data:
            continue
        root = data[f"root_{mode}"][:n, 2]
        height.plot(time, root, label=label, color=color)
        frames = np.flatnonzero(active >= 0)
        side = active[frames]
        error = np.full(n, np.nan)
        error[frames] = root[frames] + offsets[frames, side] - ankle_targets[side]
        ankle.plot(time, error, label=label, color=color)
    height.set_ylabel("Pelvis Z (m)")
    height.legend(ncols=2)
    ankle.set_ylabel("Active ankle\nheight offset (m)")
    stance.step(time, active, where="post", color="tab:green")
    stance.set(yticks=[-1, 0, 1], yticklabels=["None", "Right", "Left"],
               ylabel="Anchor", xlabel="Time after calibration (s)")
    stance.scatter(time[changes], active[changes], color="0.25", s=6, label="New anchor")
    stance.legend(loc="lower right")
    for ax in (height, ankle, stance):
        ax.grid(alpha=0.25)
        if time_range is not None:
            ax.set_xlim(time_range)
    if time_range is not None:
        sample = (time >= time_range[0]) & (time <= time_range[1])
        if not sample.any():
            raise ValueError("The requested height range contains no scored frames")
        for ax in (height, ankle):
            curves = [line.get_ydata()[sample] for line in ax.lines]
            values = np.concatenate(curves)
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            lo, hi = values.min(), values.max()
            margin = max(0.05, 0.07 * (hi - lo))
            ax.set_ylim(lo - margin, hi + margin)
    fig.savefig(destination, dpi=150)


def animate(data, destination, start, seconds, root_mode, zupt_comparison=False):
    if "keypoints_ref" not in data:
        raise ValueError("This result lacks Xsens skeleton points. Rerun imu17.task_c before exporting the GIF.")
    if root_mode is None:
        root_mode = "coast" if "aligned_coast" in data else "contact"
    if zupt_comparison:
        root_keys = ("aligned_foot_free", "aligned_zupt", "root_ref")
        titles = ("Dual-foot integration | ZUPT off", "Dual-foot integration | ZUPT on", "Xsens reference")
        colors = ("tab:red", "tab:purple", "0.25")
        marker_label = "Support foot (ZUPT)"
        if any(key not in data for key in root_keys):
            raise ValueError("Rerun imu17.task_c with --foot-zupt before exporting a ZUPT comparison.")
    else:
        root_keys = ("aligned_free", f"aligned_{root_mode}", "root_ref")
        if root_keys[1] not in data:
            raise ValueError(f"This result lacks {root_mode} trajectories. Rerun imu17.task_c with that mode.")
        coast_seconds = float(data.get("coast_seconds", 0.15))
        constrained_label = {
            "contact": "Foot contact constraint",
            "coast": f"Foot contact + {coast_seconds:g} s XY coasting",
            "level": "Foot contact + level-ground feedback",
            "damped": "Foot contact + vertical damping",
        }[root_mode]
        titles = ("Pelvis double integration", constrained_label, "Xsens reference")
        colors = ("tab:orange", "tab:blue", "0.25")
        marker_label = "Active anchor"

    reference = data["keypoints_ref"]
    edges = data["edges"]
    edges = edges[np.all(edges < reference.shape[1], axis=1)]
    time = data["seconds"][:len(reference)]
    active = data["active"]
    frequency = float(data["frequency"])
    stride = max(1, round(frequency / 12))
    indices = np.flatnonzero((time >= start) & (time < start + seconds))[::stride]
    if not len(indices):
        raise ValueError("The requested animation range contains no paired frames")

    # The scored tracks are already aligned. Rotate only the root-relative 6D points.
    offsets = data["keypoints"][indices, :reference.shape[1]]
    alignment = Rotation.from_euler("z", float(data["evaluation_yaw_rad"]))
    offsets = alignment.apply(offsets.reshape(-1, 3)).reshape(offsets.shape)
    roots = tuple(data[key] for key in root_keys)
    poses = (offsets + roots[0][indices, None], offsets + roots[1][indices, None], reference[indices])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), subplot_kw={"projection": "3d"},
                             layout="constrained")
    stamp = fig.suptitle("")
    artists = []
    for ax, points, title, color in zip(axes, poses, titles, colors):
        segments = Line3DCollection(points[0, edges], color=color, linewidth=2.5)
        ax.add_collection3d(segments)
        path, = ax.plot([], [], [], color=color, linewidth=1, alpha=0.55)
        artists.append((segments, path))
        low = points.min(axis=(0, 1))
        high = points.max(axis=(0, 1))
        center = (low + high) / 2
        extent = np.maximum((high - low) / 2 + 0.15, 0.8)
        ax.set(xlim=(center[0]-extent[0], center[0]+extent[0]),
               ylim=(center[1]-extent[1], center[1]+extent[1]),
               zlim=(center[2]-extent[2], center[2]+extent[2]),
               xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        ax.set_box_aspect(2 * extent)
        ax.view_init(elev=23, azim=-56)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8)
        ax.set_title(title, fontsize=10)
    foot, = axes[1].plot([], [], [], marker="o", color="tab:green", linestyle="", label=marker_label)
    axes[1].legend(loc="upper left", fontsize=8)

    def update(idx):
        index = indices[idx]
        for points, root, (segments, path) in zip(poses, roots, artists):
            segments.set_segments(points[idx, edges])
            path.set_data_3d(*root[indices[0]:index+1].T)
        side = active[index]
        foot.set_data_3d(*poses[1][idx, [FEET[side]]].T if side >= 0 else ([], [], []))
        stamp.set_text(f"Task C | {time[index]:.2f} s after calibration | Panel scales differ")

    animation = FuncAnimation(fig, update, frames=len(indices))
    animation.save(destination, writer=PillowWriter(fps=frequency/stride), dpi=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--height", action="store_true", help="Plot pelvis height and anchor changes")
    parser.add_argument("--zupt-handoffs", action="store_true", help="Plot the largest direct ZUPT handoff")
    parser.add_argument("--zupt-comparison", action="store_true", help="Export a GIF comparing ZUPT off/on and Xsens")
    parser.add_argument("--pyshoe-windows", action="store_true", help="Plot PyShoe ZUPT detector windows side by side")
    parser.add_argument("--contact-detail", nargs=2, type=float, metavar=("START", "STOP"),
                        help="Plot support, anchor changes and errors for a refinement run")
    parser.add_argument("--height-range", nargs=2, type=float, metavar=("START", "STOP"),
                        help="Zoom the height plot to a range in seconds")
    parser.add_argument("--root-mode", choices=("contact", "coast", "level", "damped"),
                        help="Use coast when saved, otherwise use contact by default")
    args = parser.parse_args()
    with np.load(args.result) as data:
        if args.height:
            height_comparison(data, args.destination, args.height_range)
        elif args.pyshoe_windows:
            if "zupt_window" not in data:
                parser.error("rerun imu17.task_c with --pyshoe-window before plotting detector windows")
            pyshoe_windows(data, args.destination)
        elif args.zupt_handoffs:
            if "aligned_zupt" not in data:
                parser.error("rerun imu17.task_c with --foot-zupt before plotting handoffs")
            zupt_handoffs(data, args.destination)
        elif args.contact_detail is not None:
            if "aligned_coast_refined" not in data:
                parser.error("rerun imu17.task_c with --refine-contact before plotting contact details")
            contact_detail(data, args.destination, *args.contact_detail)
        elif args.destination.suffix.lower() == ".gif":
            animate(data, args.destination, args.start, args.seconds, args.root_mode, args.zupt_comparison)
        else:
            trajectory(data, args.destination)


if __name__ == "__main__":
    main()
