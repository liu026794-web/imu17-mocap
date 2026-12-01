"""Causal near-zero foot-motion detection and position updates."""

import numpy as np
from scipy.constants import g
from scipy.signal import lfilter


def support_mask(acc, gyr, frequency, gravity=g, gyro_limit=0.65, acc_limit=0.65,
                 window_seconds=0.08, exit_scale=1.0):
    """Use trailing RMS, optionally widening both thresholds for an existing contact."""
    if not np.isfinite(exit_scale) or exit_scale < 1:
        raise ValueError("Contact exit scale must be finite and at least one")
    window = max(1, round(window_seconds * frequency))
    kernel = np.full(window, 1 / window)
    gyr_energy = lfilter(kernel, [1], np.sum(gyr**2, axis=-1), axis=0)
    acc_energy = lfilter(kernel, [1], (np.linalg.norm(acc, axis=-1) - gravity)**2, axis=0)
    quiet = (gyr_energy < gyro_limit**2) & (acc_energy < acc_limit**2)
    quiet[:window - 1] = False
    if exit_scale != 1.0:
        stay = ((gyr_energy < (gyro_limit * exit_scale)**2)
                & (acc_energy < (acc_limit * exit_scale)**2))
        # Each foot can keep its own contact state, but must pass the strict test to enter.
        for i in range(window, len(quiet)):
            quiet[i] |= quiet[i - 1] & stay[i]
    return quiet


def integrate(acceleration, dt, zero_velocity=None):
    """Integrate identical acceleration with optional hard zero-velocity updates."""
    position = np.zeros_like(acceleration, dtype=float)
    velocity = np.zeros(3)
    for i in range(1, len(position)):
        next_velocity = velocity + acceleration[i] * dt
        if zero_velocity is not None and zero_velocity[i]:
            next_velocity.fill(0)
        position[i] = position[i - 1] + 0.5 * (velocity + next_velocity) * dt
        velocity = next_velocity
    return position


def anchor_root(acceleration, foot_offsets, support, dt, level_ankle_z=None, gap_damping=False,
                coast_xy=False, *, coast_seconds=0.15, foot_positions=None, gap_velocity_seconds=0.0):
    """Use a fixed stance ankle or blend toward a separately integrated ZUPT foot."""
    root = np.zeros_like(acceleration, dtype=float)
    active = np.full(len(root), -1, dtype=int)
    velocity = np.zeros(3)
    anchor = np.zeros(3)
    handoff_offset = np.zeros(3)
    foot = -1
    height_gain = -np.expm1(-dt / 0.25)
    if gap_damping and level_ankle_z is None:
        raise ValueError("Vertical gap damping requires a level-ground ankle reference")
    # Exact velocity update for dv_z/dt = a_z - v_z / tau with constant a_z per frame.
    gap_tau = 0.15
    gap_gain = -np.expm1(-dt / gap_tau)
    coast_frames = round(coast_seconds / dt) if coast_xy else 0
    gap_velocity_frames = round(gap_velocity_seconds / dt)
    stance_start = 0
    last_anchor_frame = None
    for i in range(len(root)):
        old_foot = foot
        if i and old_foot >= 0 and support[i, old_foot]:
            correction_step = np.zeros(3)
            if level_ankle_z is not None:
                # Leave XY fixed and gradually move the ankle height to its static reference.
                height_error = level_ankle_z[old_foot] - anchor[2]
                height_step = np.clip(height_gain * height_error, -0.5 * dt, 0.5 * dt)
                correction_step[2] = height_step
                anchor[2] += height_step
            if foot_positions is not None:
                correction_step = -height_gain * handoff_offset
                handoff_offset += correction_step
                anchor = foot_positions[i, foot] + handoff_offset
            root[i] = anchor - foot_offsets[i, old_foot]
            velocity = (root[i] - root[i - 1]) / dt
            # Feedback is a position correction rather than motion to extrapolate in a gap.
            velocity -= correction_step / dt
        else:
            candidates = np.flatnonzero(support[i])
            if i:
                if len(candidates):
                    # A new anchor starts where its foot already is in the world.
                    root[i] = root[i - 1] + velocity * dt
                else:
                    if gap_velocity_frames and old_foot >= 0 and i - 1 > stance_start:
                        # Average only within the ending stance, avoiding the previous handoff.
                        begin = max(stance_start, i - 1 - gap_velocity_frames)
                        velocity[:2] = (root[i - 1, :2] - root[begin, :2]) / ((i - 1 - begin) * dt)
                    next_velocity = velocity + acceleration[i] * dt
                    if last_anchor_frame is not None and i - last_anchor_frame <= coast_frames:
                        next_velocity[:2] = velocity[:2]
                    if gap_damping:
                        next_velocity[2] = ((1 - gap_gain) * velocity[2]
                                            + gap_tau * gap_gain * acceleration[i, 2])
                    root[i] = root[i - 1] + 0.5 * (velocity + next_velocity) * dt
                    velocity = next_velocity
            foot = int(candidates[0]) if len(candidates) else -1
            if foot >= 0:
                stance_start = i
                anchor = root[i] + foot_offsets[i, foot]
                if foot_positions is not None:
                    handoff_offset = anchor - foot_positions[i, foot]
        if foot >= 0:
            last_anchor_frame = i
        active[i] = foot
    return root, active
