# Tactical insights from team-classified tracks. Pure geometry in
# pixel space, no extra ML:
#   compactness: mean pairwise distance within a team, per frame
#   pressing: mean distance to the nearest opponent, per frame
#   territorial control: detection counts per grid cell, per team
#   formation: average positions over a frame window, split into
#     thirds along the pitch axis (x side-on, y behind-goal). Too few
#     players visible means "unknown", not an invented formation.
#   key moments: sharp changes in compactness or pressing
# Officials (team 2) are excluded throughout. Formation labels are
# estimates and should be shown as such in the UI.


import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist


# 1. Compactness

def compute_compactness(tracks_df: pd.DataFrame, team_col: str = "team") -> pd.DataFrame:
    """
    Per-frame compactness for each team (0 and 1 only: excludes officials, team==2).
    Compactness = mean pairwise Euclidean distance between all same-team players
    visible in that frame.

    Returns a DataFrame: frame | team_a_compactness | team_b_compactness
    Frames where a team has fewer than 2 players visible are NaN.
    """
    records = []
    for frame_id, group in tracks_df.groupby("frame"):
        row = {"frame": int(frame_id)}
        for team_id, label in [(0, "team_a"), (1, "team_b")]:
            pts = group[group[team_col] == team_id][["cx", "cy"]].to_numpy()
            if len(pts) >= 2:
                dists = cdist(pts, pts)
                # mean of upper triangle only (avoid double-counting pair distances)
                upper = dists[np.triu_indices(len(pts), k=1)]
                row[f"{label}_compactness"] = float(upper.mean())
            else:
                row[f"{label}_compactness"] = np.nan
        records.append(row)

    return pd.DataFrame(records).sort_values("frame").reset_index(drop=True)


def summarise_compactness(compactness_df: pd.DataFrame) -> dict:
    """High-level summary stats for each team's compactness over the clip."""
    result = {}
    for label in ["team_a", "team_b"]:
        col = f"{label}_compactness"
        series = compactness_df[col].dropna()
        if len(series) == 0:
            result[label] = {"mean": None, "std": None, "trend": "unknown"}
            continue
        mean_val = float(series.mean())
        std_val = float(series.std())
        # simple linear trend: positive = team spread out more over time (attacking),
        # negative = team compressed over time (defensive)
        if len(series) > 10:
            slope = float(np.polyfit(np.arange(len(series)), series.values, 1)[0])
            trend = "expanding" if slope > 0.5 else ("contracting" if slope < -0.5 else "stable")
        else:
            trend = "stable"
        result[label] = {"mean": round(mean_val, 1), "std": round(std_val, 1), "trend": trend}
    return result


# 2. Pressing Intensity

def compute_pressing(tracks_df: pd.DataFrame, team_col: str = "team") -> pd.DataFrame:
    """
    Per-frame pressing intensity for each team.
    Pressing score = average distance from each player to their nearest opponent.
    Low score = pressing hard. High score = sitting deep.

    Returns: frame | team_a_press | team_b_press
    """
    records = []
    for frame_id, group in tracks_df.groupby("frame"):
        row = {"frame": int(frame_id)}
        team_a_pts = group[group[team_col] == 0][["cx", "cy"]].to_numpy()
        team_b_pts = group[group[team_col] == 1][["cx", "cy"]].to_numpy()

        if len(team_a_pts) > 0 and len(team_b_pts) > 0:
            # Team A pressing Team B: for each Team A player, what's the
            # nearest Team B player distance?
            dists_a_to_b = cdist(team_a_pts, team_b_pts).min(axis=1)
            row["team_a_press"] = float(dists_a_to_b.mean())

            dists_b_to_a = cdist(team_b_pts, team_a_pts).min(axis=1)
            row["team_b_press"] = float(dists_b_to_a.mean())
        else:
            row["team_a_press"] = np.nan
            row["team_b_press"] = np.nan

        records.append(row)

    return pd.DataFrame(records).sort_values("frame").reset_index(drop=True)


def summarise_pressing(pressing_df: pd.DataFrame) -> dict:
    """Returns average pressing score per team. Lower = more aggressive press."""
    result = {}
    for label in ["team_a", "team_b"]:
        col = f"{label}_press"
        series = pressing_df[col].dropna()
        if len(series) == 0:
            result[label] = {"avg_press_dist": None, "intensity": "unknown"}
        else:
            avg = float(series.mean())
            # intensity label: relative to median of both teams combined
            result[label] = {
                "avg_press_dist": round(avg, 1),
                # will be labelled relative to the other team in app.py
            }
    # Label which team pressed more aggressively
    a = result.get("team_a", {}).get("avg_press_dist")
    b = result.get("team_b", {}).get("avg_press_dist")
    if a is not None and b is not None:
        result["more_aggressive_presser"] = "Team A" if a < b else "Team B"
    else:
        result["more_aggressive_presser"] = "Unknown"
    return result


# 3. Territorial Control

def compute_territorial_control(
    tracks_df: pd.DataFrame,
    grid_cols: int = 6,
    grid_rows: int = 4,
    team_col: str = "team",
) -> dict:
    """
    Divides the frame into a grid and counts detections per team per cell.
    Returns a dict with:
      - 'grid_cols', 'grid_rows'
      - 'team_a_grid': 2D array (grid_rows × grid_cols) of detection counts
      - 'team_b_grid': same
      - 'dominance_grid': 2D array where >0 = Team A dominates, <0 = Team B,
                          values scaled to [-1, 1]
      - 'frame_w', 'frame_h': inferred from max observed cx/cy
    """
    frame_w = float(tracks_df["cx"].max()) + 1
    frame_h = float(tracks_df["cy"].max()) + 1

    cell_w = frame_w / grid_cols
    cell_h = frame_h / grid_rows

    grid_a = np.zeros((grid_rows, grid_cols), dtype=float)
    grid_b = np.zeros((grid_rows, grid_cols), dtype=float)

    for _, row in tracks_df.iterrows():
        team = int(row[team_col])
        if team not in (0, 1):
            continue
        col_idx = min(int(row["cx"] / cell_w), grid_cols - 1)
        row_idx = min(int(row["cy"] / cell_h), grid_rows - 1)
        if team == 0:
            grid_a[row_idx, col_idx] += 1
        else:
            grid_b[row_idx, col_idx] += 1

    total = grid_a + grid_b
    total_safe = np.where(total == 0, 1, total)  # avoid divide by zero
    dominance = (grid_a - grid_b) / total_safe   # range [-1, 1]

    return {
        "grid_cols": grid_cols,
        "grid_rows": grid_rows,
        "team_a_grid": grid_a,
        "team_b_grid": grid_b,
        "dominance_grid": dominance,
        "frame_w": frame_w,
        "frame_h": frame_h,
    }


# 4. Formation Snapshot

def _average_positions(tracks_df, team_col, team_id, frame_lo, frame_hi,
                       shot_value):
    # Mean position per track over the window, so one frame of
    # detection jitter does not decide the formation. Tracks seen
    # only once or twice in a long window are left out: they are
    # usually fragments, not players holding a position.
    window = tracks_df[(tracks_df["frame"] >= frame_lo)
                       & (tracks_df["frame"] <= frame_hi)
                       & (tracks_df[team_col] == team_id)]
    if shot_value is not None and "shot_id" in window.columns:
        window = window[window["shot_id"] == shot_value]
    if window.empty:
        return np.zeros((0, 2))
    distinct_frames = window["frame"].nunique()
    min_obs = 3 if distinct_frames >= 10 else 1
    grouped = window.groupby("track_id").agg(
        cx=("cx", "mean"), cy=("cy", "mean"), n=("frame", "size"))
    grouped = grouped[grouped["n"] >= min_obs]
    return grouped[["cx", "cy"]].to_numpy(dtype=float)


def _formation_for_team(pts, own_goal_on_low, n_bands, min_players,
                        exclude_goalkeeper, axis=0):
    # Bands are thirds of the team's own spread along the pitch
    # axis (x in a normal side-on broadcast view, y in a
    # behind-the-goal tactical view). Using the team's spread (not the full
    # frame width) keeps this meaningful when the camera is zoomed
    # into one half. Band order runs defence to attack.
    result = {"formation": "unknown", "bands": [], "positions": pts,
              "players_counted": 0, "goalkeeper_excluded": False}
    if len(pts) < min_players:
        return result

    counted = pts
    if exclude_goalkeeper and len(pts) >= 10:
        # With nearly a full team visible, a player isolated at one
        # x extreme is most likely the goalkeeper, who is not part
        # of the formation string. This is a heuristic: an isolated
        # striker can look the same, which is why it only applies
        # with 10+ players and a clear gap.
        order = np.argsort(pts[:, axis])
        sorted_x = pts[order, axis]
        spread = sorted_x[-1] - sorted_x[0]
        left_gap = sorted_x[1] - sorted_x[0]
        right_gap = sorted_x[-1] - sorted_x[-2]
        if spread > 0 and max(left_gap, right_gap) >= 0.12 * spread:
            drop = order[0] if left_gap >= right_gap else order[-1]
            counted = np.delete(pts, drop, axis=0)
            result["goalkeeper_excluded"] = True

    if len(counted) < min_players - 1:
        return result

    x_min, x_max = counted[:, axis].min(), counted[:, axis].max()
    if x_max - x_min < 1:
        return result
    edges = np.linspace(x_min, x_max, n_bands + 1)
    # Last band includes its right edge so the furthest player counts.
    band_index = np.clip(np.searchsorted(edges, counted[:, axis], side="right") - 1,
                         0, n_bands - 1)
    bands = [int((band_index == b).sum()) for b in range(n_bands)]
    if not own_goal_on_low:
        bands = bands[::-1]

    result["bands"] = bands
    result["players_counted"] = int(len(counted))
    # An empty middle third means the team sat in two lines, so the
    # string drops the zero ("5-6", not "5-0-6"). The raw bands list
    # above keeps the zero for anyone who wants the full split.
    result["formation"] = "-".join(str(b) for b in bands if b > 0)
    return result


def _best_formation_window(tracks_df, both, team_col, half, median_frame):
    # Search candidate averaging windows and return the centre (and
    # shot) whose window yields the most averaged positions for the
    # smaller team, then the most overall. This optimises exactly
    # what the min_players threshold measures: tracks with at least
    # min_obs observations inside the window, within one shot.
    # Centring on the single most visible frame is not the same
    # thing: that frame can be a brief spike of fragment tracks
    # that the min-observation filter then throws away, while a
    # shifted window holds both teams steadily.
    #
    # Cost: candidate centres are actual processed frames stepped
    # by at least 25 true frames, with the step widened so there
    # are never more than about 240 candidates however long the
    # clip is. Counting is vectorised per track over all candidate
    # windows (two searchsorted calls per track), so the search is
    # O(tracks x candidates) with a small constant, not a rescan
    # of the whole tracks table per candidate.
    frames = np.sort(both["frame"].unique())
    span = int(frames[-1] - frames[0])
    step = max(25, span // 240)
    centers = [int(frames[0])]
    for f in frames[1:]:
        if int(f) - centers[-1] >= step:
            centers.append(int(f))
    if centers[-1] != int(frames[-1]):
        centers.append(int(frames[-1]))
    centers = np.array(centers, dtype=float)
    lo = centers - half
    hi = centers + half

    # Shot at each candidate centre: the modal shot among team
    # rows on that frame, matching the single-shot constraint the
    # averaging step applies. No shot column means one group.
    both = both.copy()
    if "shot_id" in both.columns:
        both["_shot"] = both["shot_id"].fillna(-1)
        vc = (both.groupby(["frame", "_shot"]).size()
              .reset_index(name="n")
              .sort_values(["frame", "n"], ascending=[True, False])
              .drop_duplicates("frame"))
        shot_at = dict(zip(vc["frame"], vc["_shot"]))
        center_shots = [shot_at.get(int(c), -1) for c in centers]
    else:
        both["_shot"] = -1
        center_shots = [-1] * len(centers)

    # Per team and shot: distinct processed frames (for the
    # min-observation rule) and each track's observation frames.
    distinct = {}
    track_frames = {}
    for (team_id, shot), sub in both.groupby([team_col, "_shot"]):
        distinct[(team_id, shot)] = np.sort(sub["frame"].unique())
        track_frames[(team_id, shot)] = [
            np.sort(g["frame"].to_numpy(dtype=float))
            for _, g in sub.groupby("track_id")]

    counts = np.zeros((2, len(centers)), dtype=int)
    for shot in set(center_shots):
        idx = np.array([i for i, s in enumerate(center_shots)
                        if s == shot])
        for team_id in (0, 1):
            key = (team_id, shot)
            if key not in distinct:
                continue
            d_frames = distinct[key]
            d_count = (np.searchsorted(d_frames, hi[idx], side="right")
                       - np.searchsorted(d_frames, lo[idx], side="left"))
            # Same rule as _average_positions.
            min_obs = np.where(d_count >= 10, 3, 1)
            for obs_frames in track_frames[key]:
                obs = (np.searchsorted(obs_frames, hi[idx], side="right")
                       - np.searchsorted(obs_frames, lo[idx], side="left"))
                counts[team_id, idx] += (obs >= min_obs)

    smaller = counts.min(axis=0)
    total = counts.sum(axis=0)
    best_i = max(range(len(centers)),
                 key=lambda i: (int(smaller[i]), int(total[i]),
                                -abs(int(centers[i]) - median_frame)))
    shot_value = center_shots[best_i]
    if "shot_id" not in tracks_df.columns:
        shot_value = None
    return int(centers[best_i]), shot_value


def estimate_formation(tracks_df, frame_idx=None, team_col="team",
                       n_bands=3, window_frames=150, min_players=7,
                       exclude_goalkeeper=True, axis="auto"):
    # Formation estimate from average positions over a window of
    # frames around frame_idx (default: a typical frame where both
    # teams are visible). Players are split into thirds along the
    # pitch axis: axis="x" for a side-on broadcast view, axis="y"
    # for a behind-the-goal view where pitch length runs vertically
    # in the frame. axis="auto" (default) picks whichever axis
    # separates the two team centroids more, since the teams sit in
    # opposite halves along the pitch length.
    #
    # With fewer than min_players averaged positions for a team the
    # formation is "unknown" with empty bands. A zoomed clip showing
    # 3 players per team cannot support a formation call, and
    # inventing one (the old equal-count bands always produced
    # something like 1-1-1) is worse than saying so.
    #
    # Returns frame_used, team_a/team_b dicts with formation, bands,
    # positions, players_counted, goalkeeper_excluded, plus
    # team_a_hull/team_b_hull (ConvexHull or None).
    if tracks_df.empty:
        empty = {"formation": "unknown", "bands": [],
                 "positions": np.zeros((0, 2)), "players_counted": 0,
                 "goalkeeper_excluded": False}
        return {"frame_used": 0, "team_a": dict(empty), "team_b": dict(empty),
                "team_a_hull": None, "team_b_hull": None}

    half = max(0, window_frames // 2)
    shot_value = None
    if frame_idx is None:
        # Search candidate windows for the one whose averaged
        # positions clear min_players for both teams by the widest
        # margin, instead of centring on one best frame. The
        # default 150-frame window is in true video frames: at
        # stride 3 on the 18s sample clip (760 frames, about 253
        # processed) it spans 50 processed frames, roughly 3.5
        # seconds, long enough for the min-observation filter to
        # drop fragments while players still hold roughly one
        # shape around kickoff. Ties go to the centre closest to
        # the clip median, so the window is not needlessly pushed
        # against either end.
        both = tracks_df[tracks_df[team_col].isin([0, 1])]
        frame_idx = int(tracks_df["frame"].median())
        if not both.empty:
            frame_idx, shot_value = _best_formation_window(
                tracks_df, both, team_col, half, frame_idx)
    elif "shot_id" in tracks_df.columns:
        # Stay inside one shot: averaging positions across a camera
        # cut mixes two different views of the pitch.
        at_frame = tracks_df[tracks_df["frame"] == frame_idx]
        if not at_frame.empty and at_frame["shot_id"].notna().any():
            shot_value = at_frame["shot_id"].mode().iloc[0]
    positions = {}
    for team_id, key in [(0, "team_a"), (1, "team_b")]:
        positions[key] = _average_positions(
            tracks_df, team_col, team_id, frame_idx - half,
            frame_idx + half, shot_value)

    if axis == "auto":
        axis = "x"
        if len(positions["team_a"]) and len(positions["team_b"]):
            gap = np.abs(positions["team_a"].mean(axis=0)
                         - positions["team_b"].mean(axis=0))
            axis = "y" if gap[1] > gap[0] else "x"

    # The team sitting further left (or higher, on the y axis) is
    # assumed to defend that goal, so its bands read from that end;
    # the other team reads from the opposite end. Both then come
    # out as defence-midfield-attack.
    axis_idx = 1 if axis == "y" else 0
    centroids = {key: (pts[:, axis_idx].mean() if len(pts) else None)
                 for key, pts in positions.items()}
    result = {"frame_used": int(frame_idx), "axis_used": axis}
    for key in ("team_a", "team_b"):
        other = "team_b" if key == "team_a" else "team_a"
        own_low = True
        if centroids[key] is not None and centroids[other] is not None:
            own_low = centroids[key] <= centroids[other]
        team_result = _formation_for_team(
            positions[key], own_low, n_bands, min_players,
            exclude_goalkeeper, axis=axis_idx)
        result[key] = team_result
        hull = None
        if len(positions[key]) >= 3:
            try:
                hull = ConvexHull(positions[key])
            except Exception:
                hull = None
        result[f"{key}_hull"] = hull
    return result


# 5. Key Moments Detection

def detect_key_moments(
    compactness_df: pd.DataFrame,
    pressing_df: pd.DataFrame,
    compactness_threshold: float = 30.0,
    press_threshold: float = 40.0,
    min_gap_frames: int = 15,
) -> list[dict]:
    """
    Detects frames where compactness or pressing changes significantly.
    Returns a list of event dicts: {frame, event_type, team, description}

    min_gap_frames: suppress duplicate events within this many frames of each other.
    """
    events = []

    def detect_jumps(series: pd.Series, frames: pd.Series, threshold: float, label: str):
        """Returns frame indices where the series changes by > threshold."""
        diffs = series.diff().abs()
        jump_frames = frames[diffs > threshold].tolist()
        # suppress duplicates within min_gap_frames
        filtered = []
        last = -999
        for f in sorted(jump_frames):
            if f - last >= min_gap_frames:
                filtered.append(int(f))
                last = f
        return filtered

    # Compactness jumps
    for team_label, col in [("Team A", "team_a_compactness"), ("Team B", "team_b_compactness")]:
        if col not in compactness_df.columns:
            continue
        series = compactness_df[col].ffill()  # pandas 3.0 compatible (replaces fillna(method='ffill'))
        jump_frames = detect_jumps(series, compactness_df["frame"], compactness_threshold, team_label)
        for f in jump_frames:
            idx_matches = compactness_df[compactness_df["frame"] == f].index
            if len(idx_matches) == 0:
                continue
            direction = "compressed" if series.diff().iloc[idx_matches[0]] < 0 else "stretched"
            events.append({
                "frame": f,
                "event_type": "shape_change",
                "team": team_label,
                "description": f"{team_label} shape {direction} (compactness shift)",
            })

    # Pressing intensity jumps
    for team_label, col in [("Team A", "team_a_press"), ("Team B", "team_b_press")]:
        if col not in pressing_df.columns:
            continue
        series = pressing_df[col].ffill()  # pandas 3.0 compatible
        jump_frames = detect_jumps(series, pressing_df["frame"], press_threshold, team_label)
        for f in jump_frames:
            idx_matches = pressing_df[pressing_df["frame"] == f].index
            if len(idx_matches) == 0:
                continue
            direction = "intensified press" if series.diff().iloc[idx_matches[0]] < 0 else "dropped off press"
            events.append({
                "frame": f,
                "event_type": "press_change",
                "team": team_label,
                "description": f"{team_label} {direction}",
            })

    # Sort by frame
    events.sort(key=lambda e: e["frame"])
    return events


# Public entry point

def run_tactical_insights(tracks_df: pd.DataFrame, team_col: str = "team") -> dict:
    """
    Orchestrates all insight computations and returns a single dict consumed
    by app.py. All computations are done on the full-clip tracks_df (not
    frame-by-frame in the app loop -- this runs once after the pipeline).

    Returns:
        {
          'compactness_df': DataFrame (per-frame),
          'compactness_summary': dict,
          'pressing_df': DataFrame (per-frame),
          'pressing_summary': dict,
          'territorial': dict,
          'formation': dict,
          'key_moments': list[dict],
        }
    """
    # Only operate on team-classified rows (team 0 and 1, not officials)
    team_df = tracks_df[tracks_df[team_col].isin([0, 1])].copy()

    if team_df.empty:
        return {
            "compactness_df": pd.DataFrame(),
            "compactness_summary": {},
            "pressing_df": pd.DataFrame(),
            "pressing_summary": {},
            "territorial": {},
            "formation": {},
            "key_moments": [],
        }

    compactness_df = compute_compactness(team_df, team_col)
    compactness_summary = summarise_compactness(compactness_df)

    pressing_df = compute_pressing(team_df, team_col)
    pressing_summary = summarise_pressing(pressing_df)

    territorial = compute_territorial_control(team_df, team_col=team_col)
    formation = estimate_formation(team_df, team_col=team_col)

    key_moments = detect_key_moments(compactness_df, pressing_df)

    return {
        "compactness_df": compactness_df,
        "compactness_summary": compactness_summary,
        "pressing_df": pressing_df,
        "pressing_summary": pressing_summary,
        "territorial": territorial,
        "formation": formation,
        "key_moments": key_moments,
    }
