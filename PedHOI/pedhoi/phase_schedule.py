"""Shared mapping from the detector's source frames to retargeting time."""

import numpy as np


def event_frames(report):
    frames = tuple(report["events"][name]["frame"] for name in ("grasp", "liftoff", "touchdown", "release"))
    grasp, lift, land, release = frames
    if not 0 <= grasp <= lift < land <= release < report["frames"]:
        raise ValueError(f"Invalid ground-carry phase order: {frames}")
    return frames


def source_frame_indices(source_time, source_fps, source_frames):
    times = np.arange(source_frames) / source_fps
    right = np.clip(np.searchsorted(source_time, times), 1, len(source_time) - 1)
    left = right - 1
    return np.where(times - source_time[left] <= source_time[right] - times, left, right)


def smoothstep(value):
    x = np.clip(value, 0, 1)
    return x**3 * (10 - 15*x + 6*x*x)


def grip_blend(source_frames, frames):
    grasp, lift, land, release = frames
    i = np.arange(source_frames)
    close = smoothstep((i - grasp) / max(lift - grasp, 1))
    open_ = smoothstep((i - land) / max(release - land, 1))
    close[lift:] = 1
    open_[release:] = 1
    return close * (1 - open_)


def grounded_clearance(values, lift, land):
    """Remove endpoint offsets at the detector's support transitions."""
    result = np.zeros_like(values)
    u = np.linspace(0, 1, land - lift + 1)
    endpoint_offset = (1 - u) * values[lift] + u * values[land]
    result[lift:land + 1] = np.maximum(values[lift:land + 1] - endpoint_offset, 0)
    return result
