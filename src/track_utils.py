# Shared helpers for walking along one track.
# Speed and distance both need the same answer to: is this step real
# movement, or did the track jump because of a gap, a camera cut, or an
# ID switch onto a different player? Keeping that logic in one place
# stops the two modules drifting apart.

import numpy as np

# A gap longer than this (in frames) is treated as the track being lost
# and found again, so the jump across it is not counted as movement.
# 15 frames is 0.6 seconds at 25 fps.
MAX_GAP_FRAMES = 15

# Absolute ceiling on believable speed in pixels per second. This only
# really bites on high resolution clips where boxes are tall.
MAX_SPEED_PX_S = 2500.0

# A sprinting player covers roughly 5 body heights per second
# (about 9 m/s for a 1.8 m player). Double that leaves room for camera
# pan and box jitter while still rejecting teleports.
MAX_BODY_HEIGHTS_PER_SEC = 10.0


def foot_points(df):
    # Bottom centre of the box: the point closest to where the player
    # touches the ground. It moves less than the box centre when the
    # detector changes the box height between frames.
    # Falls back to cx, cy for old CSVs without box columns.
    if {"x1", "x2", "y2"}.issubset(df.columns):
        x = (df["x1"].to_numpy(dtype=float) + df["x2"].to_numpy(dtype=float)) / 2.0
        y = df["y2"].to_numpy(dtype=float)
        if {"cx", "cy"}.issubset(df.columns):
            bad = ~np.isfinite(x) | ~np.isfinite(y)
            if bad.any():
                x = np.where(bad, df["cx"].to_numpy(dtype=float), x)
                y = np.where(bad, df["cy"].to_numpy(dtype=float), y)
        return np.column_stack([x, y])
    return df[["cx", "cy"]].to_numpy(dtype=float)


def shot_ids(df):
    # Old CSVs have no shot_id column: treat the whole clip as one shot.
    if "shot_id" in df.columns:
        return df["shot_id"].fillna(0).to_numpy()
    return np.zeros(len(df), dtype=int)


def box_heights(df):
    if {"y1", "y2"}.issubset(df.columns):
        heights = df["y2"].to_numpy(dtype=float) - df["y1"].to_numpy(dtype=float)
        return np.where(heights > 0, heights, np.nan)
    return np.full(len(df), np.nan)


def step_data(group, fps=25.0, max_gap_frames=MAX_GAP_FRAMES,
              max_speed_px_s=MAX_SPEED_PX_S,
              max_body_heights_per_sec=MAX_BODY_HEIGHTS_PER_SEC):
    # group: one track, already sorted by frame.
    # Returns per-step arrays of length len(group) - 1:
    #   dist: pixels moved, dframe: frames elapsed, valid: step counts.
    # A step is rejected when the frame gap is too long, the shot
    # changed, frames do not increase, or the implied speed is above
    # the cap (body-height based when box heights are available).
    points = foot_points(group)
    frames = group["frame"].to_numpy(dtype=float)
    shots = shot_ids(group)
    heights = box_heights(group)

    if len(group) < 2:
        empty = np.array([], dtype=float)
        return {"dist": empty, "dframe": empty,
                "valid": np.array([], dtype=bool)}

    dist = np.sqrt(((np.diff(points, axis=0)) ** 2).sum(axis=1))
    dframe = np.diff(frames)
    fps = float(fps) if fps and float(fps) > 0 else 25.0

    valid = (dframe > 0) & (dframe <= max_gap_frames)
    valid &= shots[1:] == shots[:-1]
    valid &= np.isfinite(dist)

    # Speed cap: dt uses the real frame gap, so a step sampled every
    # 2 frames (frame_stride) is not double-counted.
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dframe > 0, dist * fps / np.where(dframe > 0, dframe, 1), np.inf)

    cap = np.full(len(dist), float(max_speed_px_s)) if max_speed_px_s else np.full(len(dist), np.inf)
    if max_body_heights_per_sec:
        h_before, h_after = heights[:-1], heights[1:]
        both = np.isfinite(h_before) & np.isfinite(h_after)
        avg_height = np.where(both, (h_before + h_after) / 2.0,
                              np.where(np.isfinite(h_before), h_before, h_after))
        height_cap = max_body_heights_per_sec * avg_height
        cap = np.where(np.isfinite(height_cap), np.minimum(cap, height_cap), cap)

    valid &= speed <= cap
    return {"dist": dist, "dframe": dframe, "valid": valid}
