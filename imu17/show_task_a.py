"""Display or export the 6D and 9D root-relative skeletons from a Task A NPZ."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial.transform import Rotation


def read_poses(result, samples, segment):
    poses = [result[f"keypoints_{mode}"][samples] for mode in ("6D", "9D")]
    if segment is None:
        return poses, ()
    names = result["joint_names"][:result["quats_6D"].shape[1]].tolist()
    if segment not in names:
        raise ValueError(f"Unknown IMU segment {segment!r}. Choose from: {', '.join(names)}")
    index = names.index(segment)
    axes = []
    for mode, points in zip(("6D", "9D"), poses):
        wxyz = result[f"quats_{mode}"][samples, index]
        directions = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix().swapaxes(1, 2)
        origins = np.broadcast_to(points[:, index, None, :], directions.shape)
        axes.append(np.stack((origins, origins + 0.23 * directions), axis=2))
    return poses, axes


def skeleton_view(edges, poses, time, label, heading="MTwAwinda | root-relative",
                  local_axes=(), segment=None):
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
    axis_lines = []
    if local_axes:
        colors = ("crimson", "forestgreen", "purple")
        for ax, axes_frames in zip(axes, local_axes):
            line = Line3DCollection(axes_frames[0], colors=colors, linewidths=3)
            ax.add_collection3d(line)
            axis_lines.append(line)
        figure.text(0.34, 0.91, f"{segment} local axes", ha="right", fontsize=9)
        for x, name, color in zip((0.39, 0.44, 0.49), "XYZ", colors):
            figure.text(x, 0.91, name, color=color, ha="center", weight="bold")

    def update(frame):
        title.set_text(f"{heading} | {label} = {time[frame]:.2f} s")
        for line, points in zip(lines, poses):
            line.set_segments(points[frame, edges])
        for line, axes_frames in zip(axis_lines, local_axes):
            line.set_segments(axes_frames[frame])

    return figure, update


def bind_pause(animation, figures):
    paused = False
    hints = [figure.text(0.5, 0.02, "Space: pause", ha="center", fontsize=9)
             for figure in figures]

    def toggle(event):
        nonlocal paused
        if event.key not in (" ", "space") or animation.event_source is None:
            return
        paused = not paused
        if paused:
            animation.pause()
        else:
            animation.resume()
        for figure, hint in zip(figures, hints):
            if plt.fignum_exists(figure.number):
                hint.set_text("Paused | Space: resume" if paused else "Space: pause")
                figure.canvas.draw_idle()

    for figure in figures:
        figure.canvas.mpl_connect("key_press_event", toggle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--gif", type=Path, help="Save an animated GIF")
    output.add_argument("--at", type=float, metavar="SECONDS",
                        help="Show a still frame at this original trial time")
    output.add_argument("--compare", type=Path, metavar="RESULT",
                        help="Play two results from the same trial in synchronized windows")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--axes", metavar="SEGMENT", help="Draw local XYZ axes for one IMU segment")
    args = parser.parse_args()
    with np.load(args.result) as result:
        edges = result["edges"]
        trial_time = result["time_s"]
        frequency = float(result["frequency_hz"])
        stride = max(1, round(frequency / 12))
        if args.compare:
            with np.load(args.compare) as other:
                time, left, right = np.intersect1d(trial_time, other["time_s"], return_indices=True)
                if not len(time):
                    parser.error("the results have no shared trial timestamps")
                keep = (time - time[0] <= args.seconds)
                time = time[keep][::stride]
                if not len(time):
                    parser.error("--seconds must be non-negative")
                views = []
                for recording, indices in ((result, left), (other, right)):
                    poses, axes = read_poses(recording, indices[keep][::stride], args.axes)
                    seconds = float(recording["calibration_frames"]) / float(recording["frequency_hz"])
                    figure, update = skeleton_view(recording["edges"], poses, time, "trial time",
                                                   heading=f"{seconds:g} s calibration",
                                                   local_axes=axes, segment=args.axes)
                    figure.canvas.manager.set_window_title(f"Task A | {seconds:g} s calibration")
                    update(0)
                    views.append((figure, update))

            def update_both(frame):
                for figure, update in views:
                    if plt.fignum_exists(figure.number):
                        update(frame)
                        figure.canvas.draw_idle()

            animation = FuncAnimation(views[0][0], update_both, frames=len(time),
                                      interval=1000 * stride / frequency)
            bind_pause(animation, [figure for figure, _ in views])
            plt.show()
            return

        if args.at is None:
            time = trial_time - trial_time[0]
            samples = slice(0, np.searchsorted(time, args.seconds, side="right"), stride)
        else:
            if not (trial_time[0] <= args.at <= trial_time[-1]):
                parser.error(f"--at must be between {trial_time[0]:.4f} and {trial_time[-1]:.4f} s")
            frame = int(np.argmin(np.abs(trial_time - args.at)))
            time = trial_time
            samples = slice(frame, frame + 1)
        time = time[samples]
        poses, axes = read_poses(result, samples, args.axes)
        fps = frequency / stride
    if not len(time):
        parser.error("--seconds must be non-negative")

    label = "trial time" if args.at is not None else "t"
    figure, update = skeleton_view(edges, poses, time, label, local_axes=axes, segment=args.axes)

    if args.at is not None:
        update(0)
        plt.show()
        return

    animation = FuncAnimation(figure, update, frames=len(time), interval=1000 / fps)
    if args.gif:
        animation.save(args.gif, writer=PillowWriter(fps=fps), dpi=85)
    else:
        bind_pause(animation, [figure])
        plt.show()


if __name__ == "__main__":
    main()
