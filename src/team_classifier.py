# Team classification by jersey colour.
# For each track we crop the torso region, take a representative
# colour per sampled frame, then cluster tracks with k-means.
# k=3 by default: the two largest clusters are the teams and the
# smallest is officials (referee and linesmen wear a third colour,
# and there are far fewer of them).
#
# cv2 and sklearn are imported inside the functions that need them,
# so the colour helpers below can be unit tested without them.

import argparse
import os

import numpy as np
import pandas as pd


def bgr_to_hsv(pixels):
    # pixels: (..., 3) BGR values in 0-255.
    # Returns (..., 3) with hue in degrees 0-360, saturation and
    # value in 0-1. Written in numpy so tests do not need cv2.
    px = np.asarray(pixels, dtype=float) / 255.0
    b, g, r = px[..., 0], px[..., 1], px[..., 2]
    mx = px.max(axis=-1)
    mn = px.min(axis=-1)
    diff = mx - mn

    hue = np.zeros_like(mx)
    nonzero = diff > 1e-9
    # Which channel is the max decides the hue sector.
    r_max = nonzero & (mx == r)
    g_max = nonzero & (mx == g) & ~r_max
    b_max = nonzero & ~r_max & ~g_max
    hue[r_max] = (60.0 * ((g - b)[r_max] / diff[r_max])) % 360.0
    hue[g_max] = 60.0 * ((b - r)[g_max] / diff[g_max]) + 120.0
    hue[b_max] = 60.0 * ((r - g)[b_max] / diff[b_max]) + 240.0

    sat = np.where(mx > 1e-9, diff / np.where(mx > 1e-9, mx, 1.0), 0.0)
    return np.stack([hue, sat, mx], axis=-1)


def jersey_color_from_crop(crop):
    # Median BGR colour of the jersey-like pixels in a crop, or None
    # for an empty crop. Grass-green pixels and washed-out or very
    # dark pixels (white lines, shadow, skin glare) are dropped first,
    # because the crop always contains some background.
    # If dropping them leaves too little, the crop is probably a green
    # or white jersey, so we fall back to all pixels rather than
    # returning nothing.
    if crop is None or np.asarray(crop).size == 0:
        return None
    pixels = np.asarray(crop, dtype=float).reshape(-1, 3)
    hsv = bgr_to_hsv(pixels)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    grass = (hue >= 55) & (hue <= 175) & (sat > 0.25) & (val > 0.12)
    washed_out = (sat < 0.18) | (val < 0.12)
    keep = ~grass & ~washed_out

    # Floor stays low: a far-side player's jersey crop in a
    # whole-pitch view may only contain a couple of dozen pixels.
    min_pixels = max(5, int(0.10 * len(pixels)))
    if keep.sum() < min_pixels:
        keep = ~washed_out
    if keep.sum() < min_pixels:
        keep = np.ones(len(pixels), dtype=bool)

    # Median, not mean: a few background pixels that survived the
    # filter should not drag the colour away from the jersey.
    return np.median(pixels[keep], axis=0)


def dominant_color(crop, k=1):
    # Kept for compatibility with older callers. k is ignored: the
    # median of filtered pixels replaced per-crop clustering.
    return jersey_color_from_crop(crop)


def representative_color(samples):
    # One colour per track: median across sampled frames, so one
    # occluded or blurred frame does not skew the track.
    if not samples:
        return None
    return np.median(np.asarray(samples, dtype=float), axis=0)


def crop_jersey_region(frame, x1, y1, x2, y2):
    # Torso slice of the box: skip head at the top and shorts at the
    # bottom, narrow the sides to avoid neighbours and background.
    # Bounds are clipped to the frame, boxes can stick out at edges.
    frame_h, frame_w = frame.shape[:2]
    h, w = y2 - y1, x2 - x1
    top = int(np.clip(y1 + 0.15 * h, 0, frame_h))
    bottom = int(np.clip(y1 + 0.55 * h, 0, frame_h))
    left = int(np.clip(x1 + 0.2 * w, 0, frame_w))
    right = int(np.clip(x2 - 0.2 * w, 0, frame_w))
    if bottom <= top or right <= left:
        return frame[0:0, 0:0]
    return frame[top:bottom, left:right]


def extract_track_colors(video_path, df, sample_every=3,
                         max_samples_per_track=80):
    # One pass through the video, sampling every Nth frame's
    # detections. The per-track cap keeps a long clip from building
    # up thousands of colour samples for no extra accuracy.
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    if df.empty:
        cap.release()
        return {}

    # Sample by position in the sorted frame list, not by frame
    # number, so a CSV made with frame_stride still samples evenly.
    sampled_frames = set(sorted(df["frame"].unique())[::sample_every])
    frame_to_rows = {}
    for _, row in df.iterrows():
        if row["frame"] in sampled_frames:
            frame_to_rows.setdefault(int(row["frame"]), []).append(row)

    track_colors = {}
    frame_idx = 0
    max_frame = int(df["frame"].max())
    while frame_idx <= max_frame:
        ret, frame = cap.read()
        if not ret:
            break
        for row in frame_to_rows.get(frame_idx, []):
            track_id = int(row["track_id"])
            samples = track_colors.setdefault(track_id, [])
            if len(samples) >= max_samples_per_track:
                continue
            crop = crop_jersey_region(frame, row["x1"], row["y1"],
                                      row["x2"], row["y2"])
            color = jersey_color_from_crop(crop)
            if color is not None:
                samples.append(color)
        frame_idx += 1

    cap.release()
    return {tid: samples for tid, samples in track_colors.items() if samples}


def _long_track_ids(track_ids, lengths, n_clusters):
    # Tracks long enough to define the clusters. Short tracks are
    # often fragments with noisy colour, so they get assigned to the
    # nearest centre afterwards instead of pulling a centre around.
    ordered = sorted(track_ids, key=lambda t: lengths[t], reverse=True)
    longest = lengths[ordered[0]]
    threshold = max(5, 0.25 * longest)
    long_ids = [t for t in ordered if lengths[t] >= threshold]
    if len(long_ids) < n_clusters:
        long_ids = ordered[:max(n_clusters, len(long_ids))]
    return long_ids


def cluster_teams(track_colors, n_clusters=3, separate_officials=True,
                  track_lengths=None):
    # Returns (team_labels, representative_colours) where labels are
    # 0 and 1 for the teams (largest cluster first) and 2 for the
    # officials cluster when k=3 separation is on.
    # track_lengths (rows per track) decides which tracks are "long";
    # without it, the number of colour samples is the proxy.
    from sklearn.cluster import KMeans

    track_ids = list(track_colors.keys())
    if not track_ids:
        return {}, np.zeros((0, 3))
    colours = np.array([representative_color(track_colors[tid])
                        for tid in track_ids], dtype=float)

    if len(track_ids) < 2:
        return {track_ids[0]: 0}, colours

    # With very few tracks a third "officials" cluster is just one
    # player split off a team, so fall back to two clusters.
    k = n_clusters
    if k == 3 and separate_officials and len(track_ids) < 9:
        k = 2
    k = min(k, len(track_ids))

    if track_lengths is None:
        lengths = {tid: len(track_colors[tid]) for tid in track_ids}
    else:
        lengths = {tid: int(track_lengths.get(tid, len(track_colors[tid])))
                   for tid in track_ids}

    long_ids = _long_track_ids(track_ids, lengths, k)
    long_pos = [track_ids.index(t) for t in long_ids]
    # Identical colours cannot form separate clusters.
    k = min(k, len(np.unique(colours[long_pos], axis=0)))
    if k < 2:
        return {tid: 0 for tid in track_ids}, colours
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    kmeans.fit(colours[long_pos])
    centres = kmeans.cluster_centers_

    # Every track (long ones included) takes its nearest centre.
    dists = np.sqrt(((colours[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2))
    raw_labels = dists.argmin(axis=1)

    if k == 3 and separate_officials:
        # Largest cluster is Team A, second is Team B, smallest is
        # officials. Ties break toward the lower raw label.
        counts = np.bincount(raw_labels, minlength=k)
        order = sorted(range(k), key=lambda c: (-counts[c], c))
        remap = {old: new for new, old in enumerate(order)}
        final_labels = [remap[int(label)] for label in raw_labels]
    else:
        final_labels = [int(label) for label in raw_labels]

    team_labels = {tid: int(label) for tid, label in zip(track_ids, final_labels)}
    return team_labels, colours


def save_team_annotated_video(video_path, df, team_labels, output_path):
    # Boxes coloured by team: 0 blue, 1 red, 2 officials yellow,
    # unclassified grey.
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    frame_to_rows = {}
    for _, row in df.iterrows():
        frame_to_rows.setdefault(int(row["frame"]), []).append(row)

    team_colors = {0: (255, 100, 0), 1: (0, 0, 255), 2: (0, 255, 255)}
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        for row in frame_to_rows.get(frame_idx, []):
            track_id = int(row["track_id"])
            team = team_labels.get(track_id, -1)
            color = team_colors.get(team, (128, 128, 128))
            x1, y1 = int(row["x1"]), int(row["y1"])
            x2, y2 = int(row["x2"]), int(row["y2"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            if team == 2:
                label = f"ID{track_id} Official"
            elif team == -1:
                label = f"ID{track_id}"
            else:
                label = f"ID{track_id} T{team}"
            cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def run_team_classification(video_path, csv_path, output_dir="data/output",
                            n_clusters=3, separate_officials=True):
    # Returns (df with team column, team_labels dict).
    # Tracks with no colour samples get team -1.
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"No tracking data found in {csv_path}")
    video_name = os.path.splitext(os.path.basename(csv_path))[0].replace("_tracks", "")
    os.makedirs(output_dir, exist_ok=True)

    print("Extracting jersey colors per track (reads through the video once)...")
    track_colors = extract_track_colors(video_path, df)
    print(f"Collected color samples for {len(track_colors)} tracks.")

    track_lengths = df.groupby("track_id").size().to_dict()
    track_lengths = {int(k): int(v) for k, v in track_lengths.items()}
    print(f"Clustering tracks into groups (k={n_clusters})...")
    team_labels, _ = cluster_teams(
        track_colors, n_clusters=n_clusters,
        separate_officials=separate_officials, track_lengths=track_lengths)

    df["team"] = df["track_id"].map(team_labels).fillna(-1).astype(int)
    out_csv = os.path.join(output_dir, f"{video_name}_tracks_with_teams.csv")
    df.to_csv(out_csv, index=False)

    out_video = os.path.join(output_dir, f"{video_name}_team_annotated.mp4")
    print("Rendering team-colored annotated video...")
    save_team_annotated_video(video_path, df, team_labels, out_video)

    counts = pd.Series(list(team_labels.values())).value_counts().to_dict()
    names = {0: "Team A", 1: "Team B", 2: "Official"}
    readable = {names.get(k, k): v for k, v in sorted(counts.items())}
    print("\nDone.")
    print(f"  Tracks per group: {readable}")
    print(f"  Tracks-with-teams CSV: {out_csv}")
    print(f"  Team-annotated video:  {out_video}")
    return df, team_labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to original video")
    parser.add_argument("--csv", required=True, help="Path to tracks.csv")
    parser.add_argument("--output_dir", default="data/output")
    parser.add_argument("--n_clusters", type=int, default=3,
                        help="3 = two teams + officials, 2 = two teams only")
    args = parser.parse_args()
    run_team_classification(args.video, args.csv, args.output_dir,
                            n_clusters=args.n_clusters)
