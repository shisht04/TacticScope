# Analytics over the tracks CSV: per-track distance, trajectories,
# heatmaps. Distance is in pixels, not metres: real-world distance
# would need pitch calibration, which is out of scope here.
#
# Distance uses the foot point (bottom centre of the box) and skips
# steps across long gaps, camera cuts, or impossible jumps, so an ID
# switch does not add a fake cross-pitch run to a player's total.

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display needed, just save files
import matplotlib.pyplot as plt

try:
    from track_utils import (MAX_BODY_HEIGHTS_PER_SEC, MAX_GAP_FRAMES,
                             MAX_SPEED_PX_S, step_data)
except ImportError:  # imported as src.analytics from repo root
    from src.track_utils import (MAX_BODY_HEIGHTS_PER_SEC, MAX_GAP_FRAMES,
                                 MAX_SPEED_PX_S, step_data)

# Tracks shorter than this are usually detection noise or a player
# crossing the edge of frame. The count is CSV rows, so with
# frame_stride it covers more video time: 15 rows is 0.6 seconds at
# 25 fps stride 1, or 0.75 seconds at 60 fps stride 3.
# They are flagged, not deleted, so the UI can show both counts.
DEFAULT_MIN_TRACK_FRAMES = 15

SUMMARY_COLUMNS = ["track_id", "num_frames", "first_frame", "last_frame",
                   "total_pixel_distance", "avg_x", "avg_y", "is_reliable",
                   "counted_steps", "rejected_steps"]


def flag_reliable_tracks(df, min_frames=DEFAULT_MIN_TRACK_FRAMES):
    # Copy of df with an is_reliable column: True when the track has
    # at least min_frames rows. Nothing is removed.
    df = df.copy()
    counts = df.groupby("track_id")["frame"].transform("size")
    df["is_reliable"] = counts >= min_frames
    return df


def clean_tracks(df, min_frames=DEFAULT_MIN_TRACK_FRAMES):
    # Returns (cleaned_df, report). cleaned_df keeps only tracks with
    # at least min_frames rows. report has the raw vs cleaned counts
    # so the UI can say how much was filtered out instead of silently
    # dropping tracks. The original df and CSV are untouched.
    if df.empty:
        report = {"min_frames": int(min_frames), "raw_tracks": 0,
                  "cleaned_tracks": 0, "dropped_tracks": 0,
                  "raw_rows": 0, "cleaned_rows": 0, "dropped_rows": 0,
                  "dropped_track_ids": []}
        return df.copy(), report

    counts = df.groupby("track_id").size()
    keep_ids = counts[counts >= min_frames].index
    dropped_ids = counts[counts < min_frames].index
    cleaned = df[df["track_id"].isin(keep_ids)].copy()
    report = {
        "min_frames": int(min_frames),
        "raw_tracks": int(counts.size),
        "cleaned_tracks": int(len(keep_ids)),
        "dropped_tracks": int(len(dropped_ids)),
        "raw_rows": int(len(df)),
        "cleaned_rows": int(len(cleaned)),
        "dropped_rows": int(len(df) - len(cleaned)),
        "dropped_track_ids": [int(t) for t in dropped_ids],
    }
    return cleaned, report


def compute_distance_per_track(df, fps=25.0, max_gap_frames=MAX_GAP_FRAMES,
                               max_speed_px_s=MAX_SPEED_PX_S,
                               max_body_heights_per_sec=MAX_BODY_HEIGHTS_PER_SEC,
                               min_frames=DEFAULT_MIN_TRACK_FRAMES):
    # One row per track. fps is only used for the impossible-jump cap:
    # the distance itself does not depend on it. is_reliable lets the
    # UI filter headline numbers to tracks long enough to trust.
    if df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    records = []
    for track_id, group in df.groupby("track_id"):
        group = group.sort_values("frame")
        steps = step_data(group, fps=fps, max_gap_frames=max_gap_frames,
                          max_speed_px_s=max_speed_px_s,
                          max_body_heights_per_sec=max_body_heights_per_sec)
        counted = int(steps["valid"].sum())
        distance = float(steps["dist"][steps["valid"]].sum()) if counted else 0.0
        records.append({
            "track_id": track_id,
            "num_frames": len(group),
            "first_frame": int(group["frame"].min()),
            "last_frame": int(group["frame"].max()),
            "total_pixel_distance": round(distance, 2),
            "avg_x": round(float(group["cx"].mean()), 2),
            "avg_y": round(float(group["cy"].mean()), 2),
            "is_reliable": bool(len(group) >= min_frames),
            "counted_steps": counted,
            "rejected_steps": int(len(steps["valid"]) - counted),
        })

    return (pd.DataFrame(records, columns=SUMMARY_COLUMNS)
            .sort_values("total_pixel_distance", ascending=False)
            .reset_index(drop=True))


def plot_trajectories(df, output_path, top_n=15):
    # Overlay the movement path of the top tracks by frame count.
    frame_counts = df.groupby("track_id").size().sort_values(ascending=False)
    top_ids = frame_counts.head(top_n).index

    plt.figure(figsize=(10, 6))
    cmap = plt.get_cmap("tab20")
    for i, track_id in enumerate(top_ids):
        group = df[df["track_id"] == track_id].sort_values("frame")
        plt.plot(group["cx"], group["cy"], marker="o", markersize=2,
                 linewidth=1, color=cmap(i % 20), label=f"ID {track_id}")

    plt.gca().invert_yaxis()  # image coords: y increases downward
    plt.title("Player Trajectories (top tracks by frame count)")
    plt.xlabel("x (pixels)")
    plt.ylabel("y (pixels)")
    plt.legend(fontsize=7, loc="upper right", ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_heatmap(x, y, title, output_path, bins=40):
    plt.figure(figsize=(8, 5))
    plt.hist2d(x, y, bins=bins, cmap="hot")
    plt.gca().invert_yaxis()
    plt.colorbar(label="Time spent (frame count)")
    plt.title(title)
    plt.xlabel("x (pixels)")
    plt.ylabel("y (pixels)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_analytics(csv_path, output_dir="data/output", top_n_heatmaps=5,
                  fps=25.0, min_frames=DEFAULT_MIN_TRACK_FRAMES):
    # Returns (summary, tracks_df). The summary includes every track,
    # with is_reliable marking the ones long enough for headline use.
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"No tracking data found in {csv_path}")

    video_name = os.path.splitext(os.path.basename(csv_path))[0].replace("_tracks", "")
    os.makedirs(output_dir, exist_ok=True)
    heatmap_dir = os.path.join(output_dir, "heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)

    summary = compute_distance_per_track(df, fps=fps, min_frames=min_frames)
    summary_path = os.path.join(output_dir, f"{video_name}_summary.csv")
    summary.to_csv(summary_path, index=False)

    traj_path = os.path.join(output_dir, f"{video_name}_trajectories.png")
    plot_trajectories(df, traj_path)

    overall_heatmap_path = os.path.join(output_dir, f"{video_name}_heatmap_overall.png")
    plot_heatmap(df["cx"], df["cy"], "Overall Player Position Heatmap",
                 overall_heatmap_path)

    top_tracks = summary.sort_values("num_frames", ascending=False).head(top_n_heatmaps)
    for _, row in top_tracks.iterrows():
        track_id = int(row["track_id"])
        track_df = df[df["track_id"] == track_id]
        track_heatmap_path = os.path.join(
            heatmap_dir, f"{video_name}_track{track_id}.png")
        plot_heatmap(track_df["cx"], track_df["cy"],
                     f"Heatmap - Track ID {track_id} ({int(row['num_frames'])} frames)",
                     track_heatmap_path)

    reliable = int(summary["is_reliable"].sum())
    print(f"Analytics complete for {video_name}")
    print(f"  Tracks found: {len(summary)} ({reliable} reliable, "
          f"{len(summary) - reliable} short)")
    print(f"  Summary CSV:  {summary_path}")
    print(f"  Trajectories: {traj_path}")
    print(f"  Overall heatmap: {overall_heatmap_path}")
    print(f"  Per-track heatmaps ({len(top_tracks)}): {heatmap_dir}/")
    print("\nTop 5 tracks by distance covered (pixels):")
    print(summary.head(5).to_string(index=False))
    return summary, df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to tracks.csv")
    parser.add_argument("--output_dir", default="data/output")
    parser.add_argument("--top_n_heatmaps", type=int, default=5)
    args = parser.parse_args()
    run_analytics(args.csv, args.output_dir, args.top_n_heatmaps)
