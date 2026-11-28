"""Causal near-zero foot-motion detection and position updates."""

import numpy as np
from scipy.constants import g
from scipy.signal import lfilter


def support_mask(acc, gyr, frequency, gravity=g, gyro_limit=0.65, acc_limit=0.65,
                 window_seconds=0.08):
    """Use trailing RMS of angular rate and acceleration norm residual."""
    window = max(1, round(window_seconds * frequency))
    kernel = np.full(window, 1 / window)
    gyr_energy = np.sum(gyr**2, axis=-1)
    acc_energy = (np.linalg.norm(acc, axis=-1) - gravity)**2
    quiet = ((lfilter(kernel, [1], gyr_energy, axis=0) < gyro_limit**2)
             & (lfilter(kernel, [1], acc_energy, axis=0) < acc_limit**2))
    quiet[:window - 1] = False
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


def anchor_root(acceleration, foot_offsets, support, dt):
    """Keep one support ankle fixed until release and propagate through gaps."""
    root = np.zeros_like(acceleration, dtype=float)
    active = np.full(len(root), -1, dtype=int)
    velocity = np.zeros(3)
    anchor = np.zeros(3)
    foot = -1
    for i in range(len(root)):
        old_foot = foot
        if i and old_foot >= 0 and support[i, old_foot]:
            root[i] = anchor - foot_offsets[i, old_foot]
            velocity = (root[i] - root[i - 1]) / dt
        else:
            candidates = np.flatnonzero(support[i])
            if i:
                if len(candidates):
                    # A new anchor starts where its foot already is in the world.
                    root[i] = root[i - 1] + velocity * dt
                else:
                    next_velocity = velocity + acceleration[i] * dt
                    root[i] = root[i - 1] + 0.5 * (velocity + next_velocity) * dt
                    velocity = next_velocity
            foot = int(candidates[0]) if len(candidates) else -1
            if foot >= 0:
                anchor = root[i] + foot_offsets[i, foot]
        active[i] = foot
    return root, active
