# Speed estimation in pixels per second.
# Real-world units would need pitch calibration (homography), so speed
# stays in px/s and is honest about being a relative metric.
#
# Steps that cross a long frame gap, a camera cut (shot_id change), or
# imply an impossible speed are rejected instead of showing up as a
# huge spike. That happens when tracking loses a player and the ID
# lands on someone else, or the broadcast cuts to a replay.

import argparse

import numpy as np
import pandas as pd

try:
    from track_utils import (MAX_BODY_HEIGHTS_PER_SEC, MAX_GAP_FRAMES,
                             MAX_SPEED_PX_S, shot_ids, step_data)
except ImportError:  # imported as src.speed_estimator from repo root
    from src.track_utils import (MAX_BODY_HEIGHTS_PER_SEC, MAX_GAP_FRAMES,
                                 MAX_SPEED_PX_S, shot_ids, step_data)


def _smooth_segment(values, smooth_window):
    # Median first to kill single-frame jitter, then a rolling mean.
    if len(values) == 0:
        return values
    series = pd.Series(values, dtype=float)
    median = series.rolling(window=3, min_periods=1, center=True).median()
    return median.rolling(window=max(1, smooth_window), min_periods=1,
                          center=True).mean().to_numpy()


def compute_speed_per_frame(df, fps, smooth_window=5,
                            max_gap_frames=MAX_GAP_FRAMES,
                            max_speed_px_s=MAX_SPEED_PX_S,
                            max_body_heights_per_sec=MAX_BODY_HEIGHTS_PER_SEC):
    # Adds speed_px_per_sec. The first row of each continuous stretch
    # of a track gets 0: there is no previous position to measure from.
    # Smoothing never crosses a rejected step, so speed from before a
    # camera cut does not bleed into the frames after it.
    df = df.copy().sort_values(["track_id", "frame"]).reset_index(drop=True)
    fps = float(fps) if fps and float(fps) > 0 else 25.0
    speeds = np.zeros(len(df), dtype=float)

    for _, group in df.groupby("track_id", sort=False):
        idx = group.index.to_numpy()
        steps = step_data(group, fps=fps, max_gap_frames=max_gap_frames,
                          max_speed_px_s=max_speed_px_s,
                          max_body_heights_per_sec=max_body_heights_per_sec)
        raw = np.zeros(len(group), dtype=float)
        if len(steps["dist"]):
            ok = steps["valid"]
            raw[1:][ok] = steps["dist"][ok] * fps / steps["dframe"][ok]
            # Segment starts: first row, plus any row whose incoming
            # step was rejected.
            starts = np.concatenate([[0], np.where(~ok)[0] + 1])
        else:
            starts = np.array([0])
        ends = np.concatenate([starts[1:], [len(group)]])
        smoothed = np.zeros(len(group), dtype=float)
        for start, end in zip(starts, ends):
            smoothed[start:end] = _smooth_segment(raw[start:end], smooth_window)
        speeds[idx] = smoothed

    df["speed_px_per_sec"] = speeds
    return df


def _sprint_bouts(speeds, frames, shots, threshold, min_sprint_frames):
    # Count runs above the threshold. A bout breaks when the speed
    # drops, the shot changes, or frames skip: a gap bigger than the
    # track's usual frame step means we did not actually see the
    # player sprinting through those frames. Using the usual step
    # (instead of assuming 1) keeps frame_stride clips working.
    if threshold <= 0 or len(speeds) == 0:
        return 0, []
    dframe = np.diff(frames)
    positive_steps = dframe[dframe > 0]
    usual_step = np.median(positive_steps) if len(positive_steps) else 1

    count = 0
    sprint_frames = []
    run = []

    def close_run():
        nonlocal count
        if len(run) >= min_sprint_frames:
            count += 1
            sprint_frames.extend(frames[i] for i in run)

    for i in range(len(speeds)):
        continues = (
            i > 0 and run
            and shots[i] == shots[i - 1]
            and 0 < frames[i] - frames[i - 1] <= max(usual_step * 1.5, usual_step)
        )
        if speeds[i] > threshold and (not run or continues):
            run.append(i)
        elif speeds[i] > threshold:
            close_run()
            run = [i]
        else:
            close_run()
            run = []
    close_run()
    return count, [int(f) for f in sprint_frames]


def compute_speed_summary(df_with_speed, sprint_percentile=75.0,
                          min_sprint_frames=3):
    # Per-track avg/top speed and sprint count. The sprint threshold
    # is a percentile of the clip's positive speeds, so it adapts to
    # resolution and camera zoom. Stationary frames (speed 0) are
    # left out of the percentile, otherwise a mostly still clip would
    # call slow jogging a sprint.
    if "speed_px_per_sec" not in df_with_speed.columns:
        raise ValueError("df must have 'speed_px_per_sec' column: "
                         "run compute_speed_per_frame first")

    columns = ["track_id", "avg_speed_px_s", "top_speed_px_s",
               "sprint_count", "sprint_threshold_px_s", "sprint_frames"]
    if df_with_speed.empty:
        return pd.DataFrame(columns=columns)

    positive = df_with_speed.loc[df_with_speed["speed_px_per_sec"] > 0,
                                 "speed_px_per_sec"].to_numpy(dtype=float)
    if len(positive) == 0 or np.all(positive == positive[0]):
        # Nobody moved, or everybody moved at one constant speed:
        # there is no meaningful sprint threshold.
        threshold = float(positive[0]) if len(positive) else 0.0
        degenerate = True
    else:
        threshold = float(np.percentile(positive, sprint_percentile))
        degenerate = threshold <= 0

    records = []
    for track_id, group in df_with_speed.groupby("track_id"):
        group = group.sort_values("frame")
        speeds = group["speed_px_per_sec"].to_numpy(dtype=float)
        frames = group["frame"].to_numpy(dtype=float)
        if degenerate:
            sprint_count, sprint_frames = 0, []
        else:
            sprint_count, sprint_frames = _sprint_bouts(
                speeds, frames, shot_ids(group), threshold, min_sprint_frames)
        records.append({
            "track_id": int(track_id),
            "avg_speed_px_s": round(float(np.mean(speeds)), 2),
            "top_speed_px_s": round(float(np.max(speeds)), 2),
            "sprint_count": int(sprint_count),
            "sprint_threshold_px_s": round(threshold, 2),
            "sprint_frames": sprint_frames,
        })

    return (pd.DataFrame(records, columns=columns)
            .sort_values("top_speed_px_s", ascending=False)
            .reset_index(drop=True))


def run_speed_estimation(tracks_df, fps, smooth_window=5,
                         sprint_percentile=75.0,
                         max_gap_frames=MAX_GAP_FRAMES,
                         max_speed_px_s=MAX_SPEED_PX_S,
                         max_body_heights_per_sec=MAX_BODY_HEIGHTS_PER_SEC):
    # Returns (tracks_df with speed_px_per_sec, per-track summary).
    df_speed = compute_speed_per_frame(
        tracks_df, fps, smooth_window, max_gap_frames=max_gap_frames,
        max_speed_px_s=max_speed_px_s,
        max_body_heights_per_sec=max_body_heights_per_sec)
    summary = compute_speed_summary(df_speed, sprint_percentile)
    return df_speed, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to tracks.csv")
    parser.add_argument("--fps", type=float, default=25.0)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    _, summary = run_speed_estimation(df, args.fps)
    if not summary.empty:
        print(f"Sprint threshold: {summary['sprint_threshold_px_s'].iloc[0]} px/s")
        print(summary.head(10)[["track_id", "avg_speed_px_s",
                                "top_speed_px_s", "sprint_count"]].to_string(index=False))
