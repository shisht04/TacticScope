# TacticScope: football match analysis
# Streamlit frontend. Pitch green on warm paper, flat cards.

import base64
import inspect
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from detect_and_track import run_detection_and_tracking
from analytics import run_analytics
from team_classifier import run_team_classification
from speed_estimator import run_speed_estimation
from tactical_insights import run_tactical_insights


st.set_page_config(
    page_title="TacticScope",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Page styling: warm paper background, hairline borders, pitch green accent.
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: #FAF9F6 !important; color: #1A2420 !important; }
.block-container {
    max-width: 1180px !important;
    padding: 64px 24px 48px 24px !important;
    margin: 0 auto !important;
}
#MainMenu { visibility: hidden !important; }
footer { visibility: hidden !important; }
[data-testid="stHeader"] { background: #FAF9F6 !important; }
[data-testid="stDeployButton"] { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E3E0D8 !important;
}
h1, h2, h3 { color: #1A2420 !important; font-family: 'Inter', sans-serif !important; }
p, li, label { color: #1A2420; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: #5F6B63 !important;
}
/* View chips: white with a hairline border, filled pitch green when selected */
[data-testid="stPills"], [data-testid="stButtonGroup"] { gap: 8px !important; margin-top: 18px !important; }
button[data-variant="pills"] {
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    border-radius: 999px !important;
    padding: 7px 18px !important;
    background: #FFFFFF !important;
    border: 1px solid #E3E0D8 !important;
    color: #1A2420 !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important;
}
button[data-variant="pills"]:hover { background: #F1EFE8 !important; }
button[data-variant="pills"][aria-checked="true"] {
    background: #14532D !important;
    border-color: #14532D !important;
    color: #FFFFFF !important;
}
button[data-variant="pills"][aria-checked="true"] * {
    color: #FFFFFF !important;
}
[data-testid="stSegmentedControl"] button {
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    background: #FFFFFF !important;
    border: 1px solid #E3E0D8 !important;
    color: #1A2420 !important;
}
[data-testid="stSegmentedControl"] button[aria-checked="true"] {
    background: #14532D !important;
    border-color: #14532D !important;
    color: #FFFFFF !important;
}
/* Buttons */
[data-testid="stButton"] button {
    background: #FFFFFF !important;
    border: 1px solid #E3E0D8 !important;
    color: #1A2420 !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important;
}
[data-testid="stButton"] button:hover {
    border-color: #14532D !important;
    color: #14532D !important;
}
[data-testid="stButton"] button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background: #14532D !important;
    border: 1px solid #14532D !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
[data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    background: #0E3D21 !important;
    border-color: #0E3D21 !important;
    color: #FFFFFF !important;
}
[data-testid="stButton"] button:disabled {
    background: #F5F5F5 !important;
    border-color: #E3E0D8 !important;
    color: #9C9C9C !important;
}
/* Inputs and upload box */
[data-baseweb="input"], [data-baseweb="select"] > div {
    border-radius: 8px !important;
    border-color: #E3E0D8 !important;
    background: #FFFFFF !important;
}
[data-testid="stFileUploader"] section {
    background: #F5F3EC !important;
    border: 1px dashed #CFCABD !important;
    border-radius: 12px !important;
}
/* Bordered container used for the analyse strip */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #E3E0D8 !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05) !important;
    background: #FFFFFF !important;
}
[data-testid="stProgress"] div[role="progressbar"] > div {
    background-color: #14532D !important;
}
[data-testid="stMetricValue"] { color: #1A2420 !important; }
[data-testid="stMetricLabel"] { color: #5F6B63 !important; }
[data-testid="stExpander"] {
    border: 1px solid #E3E0D8 !important;
    border-radius: 8px !important;
    background: #FFFFFF !important;
}
video { border-radius: 12px !important; }
[data-testid="stImage"] img { border-radius: 12px !important; }
hr { border-color: #E3E0D8 !important; margin: 20px 0 !important; }
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #FAF9F6; }
::-webkit-scrollbar-thumb { background: #CFCABD; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# Colours. Pitch green is the brand colour, on warm paper. Team A blue,
# Team B navy, officials amber. Amber is used sparingly: officials, MVP.
BRAND = "#14532D"
BRAND_DARK = "#0E3D21"
PAPER = "#FAF9F6"
INK = "#1A2420"
GREY = "#5F6B63"
FAINT = "#8A938C"
LINE = "#E3E0D8"
TA = "#2563A8"
TB = "#1E2A4A"
OFF = "#D97706"
AMBER = "#D97706"
PITCH = "#4E7D57"
LABEL = {0: "Team A", 1: "Team B", 2: "Official"}
TCOL = {0: TA, 1: TB, 2: OFF}

# CPU presets. Fast is the default so a laptop without a GPU stays usable.
# Whole-pitch clips make players small, far-side players only a few pixels
# wide at 720p, so no preset drops the image size below 640: a smaller
# input would miss those players entirely. The frame stride does the
# speed work instead. Stride 3 on a 60 fps clip still tracks at 20 fps,
# and on a 25 to 30 fps clip it gives roughly 8 to 10 fps, which is
# enough for distance and speed trends.
PRESETS = {
    "Fast": {
        "model_name": "yolov8n.pt", "imgsz": 640, "frame_stride": 3,
        "note": "Recommended for most laptops. Small model, every third frame.",
    },
    "Balanced": {
        "model_name": "yolov8n.pt", "imgsz": 960, "frame_stride": 3,
        "note": "Larger image size helps find small far-side players. Slower.",
    },
    "Quality": {
        "model_name": "yolov8s.pt", "imgsz": 1280, "frame_stride": 2,
        "note": "Larger model at full detail. Slow on CPU, use a short clip.",
    },
}

# Demo mode for the free Streamlit Community Cloud box (about 2 CPU
# cores and 2.7 GB RAM, shared with other visitors). Set the
# TACTICSCOPE_DEMO environment variable or secret to 1 on the cloud
# app only. Local runs never set it, so local behaviour is unchanged:
# all presets, no clip caps, outputs under data/output.
# In demo mode the Quality preset is hidden (yolov8s at 1280 would
# crawl and eat memory), clips are capped, and each run writes to its
# own temp folder so two visitors analysing a clip with the same name
# cannot overwrite each other.
DEMO_MAX_SECONDS = 30
DEMO_MAX_MB = 50


def demo_mode():
    flag = os.environ.get("TACTICSCOPE_DEMO", "")
    if not flag:
        try:
            flag = str(st.secrets.get("TACTICSCOPE_DEMO", ""))
        except Exception:
            flag = ""
    return flag.strip().lower() in ("1", "true", "yes")


DEMO = demo_mode()
PRESET_NAMES = ["Fast", "Balanced"] if DEMO else list(PRESETS.keys())


def clip_duration_seconds(video_path):
    """Clip length in seconds from the container, or None if unknown."""
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if fps and frames and fps > 0 and frames > 0:
            return frames / fps
    except Exception:
        pass
    return None


# Role detection on top of the k-means team labels.
# Goalkeeper: per team, the player who stays closest to a goal and moves
# least along the pitch length. Officials: the one who covers the most
# ground is kept as referee, the rest go to the nearer team centroid.
def detect_player_roles(tracks_df, merged_df):
    roles = {}
    if tracks_df is None or tracks_df.empty or merged_df is None or merged_df.empty:
        return roles
    if not {"track_id", "cx"}.issubset(tracks_df.columns):
        return roles
    if not {"track_id", "team"}.issubset(merged_df.columns):
        return roles

    avg_pos = tracks_df.groupby("track_id").agg(
        avg_x=("cx", "mean"),
        std_x=("cx", "std"),
    ).reset_index().fillna(0)
    fw = float(tracks_df["cx"].max()) or 640.0

    for team_id, lbl in [(0, "A"), (1, "B")]:
        tids = merged_df[merged_df["team"] == team_id]["track_id"].values
        if len(tids) == 0:
            continue
        tp = avg_pos[avg_pos["track_id"].isin(tids)].copy()
        if tp.empty:
            for tid in tids:
                roles[int(tid)] = "Team " + lbl
            continue
        g_left, g_right = fw * 0.10, fw * 0.90
        tp["goal_dist"] = tp["avg_x"].apply(
            lambda x: min(abs(x - g_left), abs(x - g_right))) / fw
        tp["spread_x"] = tp["std_x"] / fw
        tp["gk_score"] = tp["goal_dist"] + tp["spread_x"]
        gk_id = int(tp.loc[tp["gk_score"].idxmin(), "track_id"])
        for tid in tids:
            roles[int(tid)] = "Team " + lbl + " GK" if int(tid) == gk_id else "Team " + lbl

    off_rows = merged_df[merged_df["team"] == 2]
    if off_rows.empty:
        return roles
    if "total_pixel_distance" in off_rows.columns:
        off_rows = off_rows.sort_values("total_pixel_distance", ascending=False)
    off_rows = off_rows.reset_index(drop=True)

    def team_centroid_x(tid_vals):
        p = avg_pos[avg_pos["track_id"].isin(tid_vals)]["avg_x"]
        return float(p.mean()) if len(p) else fw / 2

    cx_a = team_centroid_x(merged_df[merged_df["team"] == 0]["track_id"].values)
    cx_b = team_centroid_x(merged_df[merged_df["team"] == 1]["track_id"].values)

    for i, row in off_rows.iterrows():
        tid = int(row["track_id"])
        if i == 0:
            roles[tid] = "Referee"
        else:
            match = avg_pos[avg_pos["track_id"] == tid]
            ax = float(match["avg_x"].iloc[0]) if not match.empty else fw / 2
            roles[tid] = "Team A" if abs(ax - cx_a) < abs(ax - cx_b) else "Team B"
    return roles


def role_color(role):
    if role and "Team A" in role:
        return TA
    if role and "Team B" in role:
        return TB
    if role and "Referee" in role:
        return OFF
    return GREY


def role_display(role, team_id):
    text = role if role else LABEL.get(int(team_id), "Unknown")
    if text.endswith(" GK"):
        return text[:-3] + " · Goalkeeper"
    return text


# Awards are plain text labels, shown as small grey chips on player cards.
def compute_awards(df):
    awd = {}
    if df is None or df.empty:
        return awd
    needed = {"track_id", "top_speed_px_s", "total_pixel_distance", "num_frames"}
    if not needed.issubset(df.columns):
        return awd

    def give(tid, lbl):
        awd.setdefault(int(tid), []).append(lbl)

    valid = df.dropna(subset=["top_speed_px_s", "total_pixel_distance"])
    if valid.empty:
        return awd
    give(valid.loc[valid["top_speed_px_s"].idxmax(), "track_id"], "Speedster")
    give(valid.loc[valid["total_pixel_distance"].idxmax(), "track_id"], "Marathon Man")
    give(df.loc[df["num_frames"].idxmax(), "track_id"], "The Engine")
    if "sprint_count" in valid.columns and valid["sprint_count"].max() > 0:
        give(valid.loc[valid["sprint_count"].idxmax(), "track_id"], "Sprint King")
    return awd


# Match story lines, built only from the analytics numbers.
# Unknown formations are skipped rather than dressed up as a shape.
def match_story(insights):
    out = []
    if not insights:
        return out
    cmp_ = insights.get("compactness_summary", {}) or {}
    prs = insights.get("pressing_summary", {}) or {}
    ter = insights.get("territorial", {}) or {}

    ca = (cmp_.get("team_a", {}) or {}).get("mean")
    cb = (cmp_.get("team_b", {}) or {}).get("mean")
    if isinstance(ca, (int, float)) and isinstance(cb, (int, float)):
        if ca < cb:
            out.append((TA, "Team A",
                        "stayed compact and well organised: tight lines, limited "
                        "the space between units, and made it harder to play through them."))
        elif cb < ca:
            out.append((TB, "Team B",
                        "maintained the tighter defensive shape, with disciplined "
                        "horizontal compactness throughout the clip."))

    presser = prs.get("more_aggressive_presser", "")
    if presser in ("Team A", "Team B"):
        c = TA if presser == "Team A" else TB
        out.append((c, presser,
                    "was the more aggressive pressing side: consistently closing down "
                    "opponents, reducing time on the ball and forcing quicker decisions."))

    dom = ter.get("dominance_grid")
    if dom is not None:
        ga = float(np.asarray(ter.get("team_a_grid", np.zeros((1, 1)))).sum())
        gb = float(np.asarray(ter.get("team_b_grid", np.zeros((1, 1)))).sum())
        if ga > gb * 1.15:
            out.append((TA, "Team A",
                        "controlled more of the pitch, with higher presence across "
                        "multiple zones during this clip."))
        elif gb > ga * 1.15:
            out.append((TB, "Team B",
                        "controlled more of the pitch, with greater zone coverage "
                        "across the horizontal thirds."))

    frm = insights.get("formation", {}) or {}
    for key, lbl, c in [("team_a", "Team A", TA), ("team_b", "Team B", TB)]:
        f = str((frm.get(key, {}) or {}).get("formation", "") or "")
        if f and f.lower() != "unknown" and f != "?" and not (f.isdigit() and int(f) < 3):
            out.append((c, lbl + " shape",
                        "aligned in an estimated " + f + " structure, based on average "
                        "player positions during the clip. Indicative only, not ground truth."))
    return out


# Small HTML pieces. Flat white cards, hairline borders, grey meta text.

def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return f"{int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)}"


def html_top_bar():
    # Dark pitch green band. The mark is a tiny pitch outline: halfway
    # line and centre circle drawn with plain divs.
    mark = (
        '<div style="position:relative;width:44px;height:28px;flex-shrink:0;'
        'border:1.5px solid rgba(255,255,255,0.85);border-radius:3px;">'
        '<div style="position:absolute;left:50%;top:0;bottom:0;width:1.5px;'
        'background:rgba(255,255,255,0.85);"></div>'
        '<div style="position:absolute;left:50%;top:50%;width:14px;height:14px;'
        'border:1.5px solid rgba(255,255,255,0.85);border-radius:50%;'
        'transform:translate(-50%,-50%);"></div>'
        '</div>'
    )
    return (
        '<div style="display:flex;justify-content:space-between;align-items:center;'
        'gap:16px;padding:16px 22px;margin-top:14px;background:' + BRAND + ';'
        'border-radius:12px;font-family:Inter,sans-serif;">'
        '<div style="display:flex;align-items:center;gap:14px;">' + mark
        + '<div>'
        '<div style="font-size:1.55rem;font-weight:750;color:#FFFFFF;'
        'letter-spacing:-0.01em;line-height:1.1;">TacticScope</div>'
        '<div style="font-size:0.8rem;color:#C9D8CC;">'
        'Player tracking and tactical analysis</div>'
        '</div></div>'
        '<div style="font-size:0.82rem;color:#C9D8CC;text-align:right;">'
        'Runs on your laptop CPU<br>No GPU needed</div>'
        '</div>'
    )


def html_footer():
    return (
        '<div style="margin-top:64px;padding:20px 0 8px;border-top:1px solid ' + LINE + ';'
        'display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;'
        'font-family:Inter,sans-serif;">'
        '<span style="font-size:0.8rem;color:' + GREY + ';">TacticScope: football match analysis</span>'
        '<span style="font-size:0.8rem;color:' + GREY + ';">Made by '
        '<span style="color:' + INK + ';font-weight:600;">shisht</span></span>'
        '</div>'
    )


def html_section_head(title, sub=""):
    sub_html = ""
    if sub:
        sub_html = ('<div style="font-size:0.88rem;color:' + GREY + ';margin-top:3px;">'
                    + sub + '</div>')
    return (
        '<div style="margin:36px 0 14px;font-family:Inter,sans-serif;">'
        '<div style="font-size:1.35rem;font-weight:650;color:' + INK + ';'
        'letter-spacing:-0.01em;line-height:1.2;">' + title + '</div>'
        + sub_html + '</div>'
    )


def html_score_badge(score):
    # Outline pill. Score is the combined player score out of 5.
    return (
        '<span title="Combined score out of 5: distance, top speed and sprints" '
        'style="background:#FFFFFF;color:' + BRAND + ';font-size:0.78rem;'
        'font-weight:650;border:1px solid ' + BRAND + ';border-radius:999px;'
        'padding:2px 10px;white-space:nowrap;">Score '
        + f"{score:.1f}" + '</span>'
    )


def html_player_card(tid, team_id, dist, top_spd, sprints, award_list,
                     mvp=False, compact=False, role="", score=None, pos=None):
    # Listing style card: pitch visual on top, title and score badge,
    # grey meta line, divider, then a plain stats row.
    color = role_color(role) if role else TCOL.get(int(team_id), GREY)
    meta = role_display(role, team_id)
    visual_h = 84 if compact else 104
    if pos is None:
        px, py = 50.0, 50.0
    else:
        px = min(92.0, max(8.0, float(pos[0]) * 100))
        py = min(84.0, max(16.0, float(pos[1]) * 100))

    mvp_chip = ""
    if mvp:
        mvp_chip = (
            '<span style="background:#FEF3C7;color:#92400E;border:1px solid #FDE68A;'
            'font-size:0.68rem;font-weight:700;border-radius:6px;padding:2px 7px;'
            'margin-left:8px;vertical-align:middle;">MVP</span>'
        )
    badge = html_score_badge(score) if score is not None else ""

    award_html = ""
    if award_list:
        chips = "".join(
            '<span style="background:#F5F5F5;color:' + GREY + ';font-size:0.72rem;'
            'border-radius:999px;padding:3px 10px;margin:0 6px 6px 0;'
            'display:inline-block;">' + str(lbl) + '</span>'
            for lbl in award_list
        )
        award_html = '<div style="margin-top:12px;">' + chips + '</div>'

    def stat(value, label):
        return (
            '<div style="flex:1;">'
            '<div style="font-size:1rem;font-weight:650;color:' + INK + ';">' + value + '</div>'
            '<div style="font-size:0.72rem;color:' + GREY + ';margin-top:1px;">' + label + '</div>'
            '</div>'
        )

    return (
        '<div style="background:#FFFFFF;border:1px solid ' + LINE + ';border-radius:12px;'
        'overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,0.05);'
        'font-family:Inter,sans-serif;margin-bottom:8px;">'
        # Visual area: flat pitch with the player marker at average position
        '<div style="position:relative;height:' + str(visual_h) + 'px;background:#DCE9DC;">'
        '<div style="position:absolute;left:50%;top:0;bottom:0;width:2px;'
        'background:rgba(255,255,255,0.8);"></div>'
        '<div style="position:absolute;left:50%;top:50%;width:56px;height:56px;'
        'border:2px solid rgba(255,255,255,0.8);border-radius:50%;'
        'transform:translate(-50%,-50%);"></div>'
        '<div style="position:absolute;left:0;top:22%;width:11%;height:56%;'
        'border:2px solid rgba(255,255,255,0.7);border-left:none;"></div>'
        '<div style="position:absolute;right:0;top:22%;width:11%;height:56%;'
        'border:2px solid rgba(255,255,255,0.7);border-right:none;"></div>'
        '<div style="position:absolute;left:' + f"{px:.1f}" + '%;top:' + f"{py:.1f}" + '%;'
        'transform:translate(-50%,-50%);width:36px;height:36px;border-radius:50%;'
        'background:' + color + ';border:2px solid #FFFFFF;'
        'display:flex;align-items:center;justify-content:center;'
        'color:#FFFFFF;font-size:0.72rem;font-weight:700;">#' + str(tid) + '</div>'
        '</div>'
        # Body
        '<div style="padding:14px 16px 16px;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'
        '<div style="font-size:1.05rem;font-weight:650;color:' + INK + ';">Player #'
        + str(tid) + mvp_chip + '</div>'
        '<div>' + badge + '</div></div>'
        '<div style="font-size:0.85rem;color:' + GREY + ';margin-top:2px;">' + meta + '</div>'
        '<div style="border-top:1px solid ' + LINE + ';margin:12px 0;"></div>'
        '<div style="display:flex;gap:8px;">'
        + stat(f"{dist:,.0f} px", "Distance")
        + stat(f"{top_spd:,.0f} px/s", "Top speed")
        + stat(str(int(sprints)), "Sprints")
        + '</div>'
        + award_html
        + '</div></div>'
    )


def html_story_card(color, team, text):
    return (
        '<div style="background:#FFFFFF;border:1px solid ' + LINE + ';border-radius:12px;'
        'padding:16px 18px;margin:8px 0;box-shadow:0 1px 3px rgba(0,0,0,0.05);'
        'font-family:Inter,sans-serif;">'
        '<div style="display:flex;align-items:center;gap:8px;margin-bottom:5px;">'
        '<span style="width:9px;height:9px;border-radius:50%;background:' + color + ';'
        'display:inline-block;"></span>'
        '<span style="font-size:0.92rem;font-weight:650;color:' + INK + ';">' + team + '</span>'
        '</div>'
        '<div style="color:#3D3D3D;font-size:0.92rem;line-height:1.6;">'
        + '<span style="font-weight:600;color:' + INK + ';">' + team + '</span> ' + text
        + '</div></div>'
    )


def html_match_hero(n_a, n_b, n_ref, vname, meta_parts):
    meta = " · ".join(meta_parts)
    ref_line = ""
    if n_ref:
        ref_line = ('<div style="font-size:0.82rem;color:' + GREY + ';margin-top:10px;">'
                    + str(n_ref) + ' referee tracked</div>')

    def side(label, count, color, align):
        return (
            '<div style="text-align:' + align + ';">'
            '<div style="display:flex;align-items:center;gap:7px;'
            'justify-content:' + ("flex-end" if align == "right" else "flex-start") + ';">'
            '<span style="width:10px;height:10px;border-radius:50%;background:' + color + ';'
            'display:inline-block;"></span>'
            '<span style="font-size:0.92rem;font-weight:650;color:' + INK + ';">' + label + '</span>'
            '</div>'
            '<div style="font-size:2.6rem;font-weight:750;color:' + INK + ';line-height:1.1;">'
            + str(count) + '</div>'
            '<div style="font-size:0.82rem;color:' + GREY + ';">players tracked</div>'
            '</div>'
        )

    return (
        '<div style="background:#FFFFFF;border:1px solid ' + LINE + ';border-radius:12px;'
        'padding:26px 28px;margin:22px 0 8px;box-shadow:0 1px 3px rgba(0,0,0,0.05);'
        'font-family:Inter,sans-serif;">'
        '<div style="font-size:1.5rem;font-weight:700;color:' + INK + ';">Match report</div>'
        '<div style="font-size:0.9rem;color:' + GREY + ';margin-top:3px;">' + str(vname)
        + (' · ' + meta if meta else '') + '</div>'
        '<div style="border-top:1px solid ' + LINE + ';margin:20px 0;"></div>'
        '<div style="display:flex;align-items:center;justify-content:center;gap:44px;">'
        + side("Team A", n_a, TA, "right")
        + '<div style="font-size:0.85rem;font-weight:600;color:' + FAINT + ';">vs</div>'
        + side("Team B", n_b, TB, "left")
        + '</div>' + ref_line + '</div>'
    )


def html_key_moments(events):
    if not events:
        return (
            '<div style="background:#FFFFFF;border:1px solid ' + LINE + ';border-radius:12px;'
            'padding:16px 18px;color:' + GREY + ';font-size:0.9rem;'
            'font-family:Inter,sans-serif;">'
            'No significant transitions detected. Try a longer clip.</div>'
        )
    rows = ""
    for i, e in enumerate(events[:16]):
        dot = TA if "Team A" in str(e.get("team", "")) else TB
        border = "" if i == 0 else "border-top:1px solid " + LINE + ";"
        rows += (
            '<div style="display:flex;align-items:flex-start;gap:12px;padding:12px 18px;'
            + border + '">'
            '<span style="width:9px;height:9px;border-radius:50%;background:' + dot + ';'
            'margin-top:6px;flex-shrink:0;display:inline-block;"></span>'
            '<div><div style="font-size:0.78rem;color:' + GREY + ';">Frame '
            + str(e.get("frame", "")) + '</div>'
            '<div style="font-size:0.92rem;color:' + INK + ';line-height:1.5;">'
            + str(e.get("description", "")) + '</div></div></div>'
        )
    return (
        '<div style="background:#FFFFFF;border:1px solid ' + LINE + ';border-radius:12px;'
        'box-shadow:0 1px 3px rgba(0,0,0,0.05);font-family:Inter,sans-serif;">'
        + rows + '</div>'
    )


def html_battle_bar(label, va, vb, higher_better=True):
    def num(v):
        try:
            return float(str(v).replace(",", ""))
        except (TypeError, ValueError):
            return 0.0

    fa, fb = num(va), num(vb)
    total = fa + fb
    pa = (fa / total) if total > 0 else 0.5
    if fa == fb:
        ahead, win_a, win_b = "Level", False, False
    elif (fa > fb) == higher_better:
        ahead, win_a, win_b = "Team A ahead", True, False
    else:
        ahead, win_a, win_b = "Team B ahead", False, True
    ahead_color = BRAND if ahead != "Level" else GREY
    ca = INK if win_a else FAINT
    cb = INK if win_b else FAINT
    wa = min(98.0, max(2.0, pa * 100))
    return (
        '<div style="background:#FFFFFF;border:1px solid ' + LINE + ';border-radius:12px;'
        'padding:16px 18px;margin:8px 0;box-shadow:0 1px 3px rgba(0,0,0,0.05);'
        'font-family:Inter,sans-serif;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;">'
        '<span style="font-size:0.92rem;font-weight:600;color:' + INK + ';">' + label + '</span>'
        '<span style="font-size:0.78rem;font-weight:600;color:' + ahead_color + ';">'
        + ahead + '</span></div>'
        '<div style="display:flex;align-items:center;gap:14px;margin-top:12px;">'
        '<div style="color:' + ca + ';font-size:1.25rem;font-weight:700;min-width:84px;'
        'text-align:right;">' + str(va) + '</div>'
        '<div style="flex:1;height:8px;border-radius:4px;background:#F0F0F0;'
        'display:flex;overflow:hidden;">'
        '<div style="width:' + f"{wa:.1f}" + '%;background:' + TA + ';"></div>'
        '<div style="flex:1;background:' + TB + ';"></div></div>'
        '<div style="color:' + cb + ';font-size:1.25rem;font-weight:700;min-width:84px;">'
        + str(vb) + '</div></div>'
        '<div style="display:flex;justify-content:space-between;font-size:0.78rem;color:'
        + GREY + ';margin-top:5px;"><span>Team A</span><span>Team B</span></div>'
        '</div>'
    )


def html_team_card(label, count, color, meta, badge_text=""):
    badge = ""
    if badge_text:
        badge = (
            '<span style="background:#FFFFFF;color:' + color + ';font-size:0.72rem;'
            'font-weight:650;border:1px solid ' + color + ';border-radius:999px;'
            'padding:2px 9px;white-space:nowrap;">'
            + badge_text + '</span>'
        )
    return (
        '<div style="background:#FFFFFF;border:1px solid ' + LINE + ';border-radius:12px;'
        'overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,0.05);'
        'font-family:Inter,sans-serif;">'
        '<div style="background:' + color + ';padding:22px;text-align:center;">'
        '<div style="font-size:2.6rem;font-weight:750;color:#FFFFFF;line-height:1;">'
        + str(count) + '</div>'
        '<div style="font-size:0.82rem;color:#FFFFFF;margin-top:4px;">players tracked</div>'
        '</div>'
        '<div style="padding:14px 16px 16px;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'
        '<span style="font-size:1.05rem;font-weight:650;color:' + INK + ';">' + label + '</span>'
        + badge + '</div>'
        '<div style="font-size:0.85rem;color:' + GREY + ';margin-top:2px;">' + meta + '</div>'
        '</div></div>'
    )


def html_formation_card(label, color, formation_value, bands,
                        players_visible=None, min_players=7):
    raw = str(formation_value or "")
    unknown = (not raw or raw.lower() == "unknown" or raw == "?"
               or (raw.isdigit() and int(raw) < 3))
    if unknown:
        big = "Not enough players visible to estimate"
        # Say how close it was: averaged positions counted in the
        # best window versus the minimum a shape call needs. The
        # threshold itself stays where it is; this only explains
        # the unknown instead of leaving it looking like a bug.
        if players_visible is not None and players_visible < min_players:
            big += (" (" + str(int(players_visible)) + " of "
                    + str(int(min_players))
                    + " needed in the best window)")
        big_size = "1.15rem"
        sub = "Too few players from this team are visible in the clip to estimate a shape."
    else:
        big = "~" + raw
        big_size = "2.2rem"
        sub = "Band split: " + " - ".join(str(b) for b in bands) if bands else ""
    return (
        '<div style="background:#FFFFFF;border:1px solid ' + LINE + ';border-radius:12px;'
        'padding:18px 20px;box-shadow:0 1px 3px rgba(0,0,0,0.05);'
        'font-family:Inter,sans-serif;">'
        '<div style="display:flex;align-items:center;gap:8px;">'
        '<span style="width:9px;height:9px;border-radius:50%;background:' + color + ';'
        'display:inline-block;"></span>'
        '<span style="font-size:0.92rem;font-weight:650;color:' + INK + ';">' + label + '</span>'
        '</div>'
        '<div style="font-size:' + big_size + ';font-weight:700;color:' + INK + ';'
        'line-height:1.2;margin-top:8px;">' + big + '</div>'
        + ('<div style="font-size:0.85rem;color:' + GREY + ';margin-top:5px;">' + sub + '</div>'
           if sub else '')
        + '<div style="font-size:0.8rem;color:' + FAINT + ';margin-top:8px;">'
        'Estimate from average positions. Not ground truth.</div>'
        '</div>'
    )


# Plotly charts: white paper, light gridlines, dark text.
# Pitch figures keep a flat muted green pitch with white markings.

def _light_layout(title="", height=230):
    return dict(
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        margin=dict(l=8, r=8, t=38, b=8), height=height,
        font=dict(family="Inter", color=GREY, size=10),
        title=dict(text=title, font=dict(size=12, color=INK), x=0.02),
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False,
                   linecolor=LINE),
        yaxis=dict(showgrid=True, gridcolor="#E9E6DC", gridwidth=1,
                   zeroline=False, tickfont=dict(size=9, color=GREY)),
        legend=dict(orientation="h", y=1.14, font=dict(size=10, color=GREY),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE,
                        font=dict(color=INK, size=12, family="Inter")),
    )


def _blank_fig(title, height=230):
    fig = go.Figure()
    fig.update_layout(**_light_layout(title, height))
    return fig


def _pitch_shapes(fw, fh, full=True):
    r = min(fw, fh) * 0.11
    shapes = [
        dict(type="rect", x0=0, y0=0, x1=fw, y1=fh,
             line=dict(color="rgba(255,255,255,0.75)", width=2.5),
             fillcolor="rgba(0,0,0,0)"),
        dict(type="line", x0=fw / 2, y0=0, x1=fw / 2, y1=fh,
             line=dict(color="rgba(255,255,255,0.65)", width=1.8)),
        dict(type="circle", x0=fw / 2 - r, y0=fh / 2 - r,
             x1=fw / 2 + r, y1=fh / 2 + r,
             line=dict(color="rgba(255,255,255,0.6)", width=1.5),
             fillcolor="rgba(0,0,0,0)"),
        dict(type="circle", x0=fw / 2 - 3, y0=fh / 2 - 3,
             x1=fw / 2 + 3, y1=fh / 2 + 3,
             line=dict(color="rgba(255,255,255,0.7)", width=1),
             fillcolor="rgba(255,255,255,0.7)"),
    ]
    if full:
        shapes += [
            dict(type="rect", x0=0, y0=fh * 0.25, x1=fw * 0.16, y1=fh * 0.75,
                 line=dict(color="rgba(255,255,255,0.55)", width=1.2),
                 fillcolor="rgba(0,0,0,0)"),
            dict(type="rect", x0=0, y0=fh * 0.37, x1=fw * 0.06, y1=fh * 0.63,
                 line=dict(color="rgba(255,255,255,0.4)", width=1),
                 fillcolor="rgba(0,0,0,0)"),
            dict(type="rect", x0=fw * 0.84, y0=fh * 0.25, x1=fw, y1=fh * 0.75,
                 line=dict(color="rgba(255,255,255,0.55)", width=1.2),
                 fillcolor="rgba(0,0,0,0)"),
            dict(type="rect", x0=fw * 0.94, y0=fh * 0.37, x1=fw, y1=fh * 0.63,
                 line=dict(color="rgba(255,255,255,0.4)", width=1),
                 fillcolor="rgba(0,0,0,0)"),
        ]
    return shapes


def pitch_figure(tracks_df):
    if tracks_df is None or tracks_df.empty:
        return _blank_fig("Player positions", 430)
    if not {"track_id", "cx", "cy", "frame"}.issubset(tracks_df.columns):
        return _blank_fig("Player positions", 430)
    df = tracks_df.copy()
    if "team" not in df.columns:
        df["team"] = -1
    avg = df.groupby("track_id").agg(
        cx=("cx", "mean"), cy=("cy", "mean"),
        team=("team", "first"), frames=("frame", "count"),
    ).reset_index()
    fw = float(df["cx"].max()) or 640.0
    fh = float(df["cy"].max()) or 360.0

    fig = go.Figure()
    max_f = float(avg["frames"].max()) or 1
    for tid, color, name, sym in [(0, TA, "Team A", "circle"),
                                  (1, TB, "Team B", "circle"),
                                  (2, OFF, "Official", "diamond")]:
        pts = avg[avg["team"] == tid]
        if pts.empty:
            continue
        sizes = 13 + (pts["frames"] / max_f * 24)
        hover = [
            f"<b>Player #{int(r['track_id'])}</b><br>{name}<br>"
            f"Activity: {int(r['frames'])} frames"
            for _, r in pts.iterrows()
        ]
        fig.add_trace(go.Scatter(
            x=pts["cx"], y=pts["cy"],
            mode="markers+text", name=name,
            marker=dict(color=color, size=sizes, symbol=sym,
                        line=dict(color="#FFFFFF", width=1.8), opacity=0.95),
            text=[f"#{int(r['track_id'])}" for _, r in pts.iterrows()],
            textfont=dict(color="white", size=7, family="Inter"),
            textposition="middle center",
            hovertext=hover, hoverinfo="text",
            customdata=pts[["track_id"]].values,
        ))

    layout = _light_layout("", 430)
    layout.update(
        shapes=_pitch_shapes(fw, fh),
        plot_bgcolor=PITCH, margin=dict(l=8, r=8, t=14, b=8),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1,
                    font=dict(color=GREY, size=11, family="Inter"),
                    bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(range=[-fw * 0.01, fw * 1.01], showgrid=False,
                   showticklabels=False, zeroline=False, fixedrange=True),
        yaxis=dict(range=[fh * 1.04, -fh * 0.04], showgrid=False,
                   showticklabels=False, zeroline=False, fixedrange=True),
        dragmode=False, clickmode="event+select",
    )
    fig.update_layout(**layout)
    return fig


def trajectory_fig(tracks_df, track_id, team_id):
    if tracks_df is None or tracks_df.empty or "cx" not in tracks_df.columns:
        return _blank_fig("Trajectory")
    td = tracks_df[tracks_df["track_id"] == track_id].sort_values("frame")
    c = TCOL.get(int(team_id), GREY)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=td["cx"], y=td["cy"], mode="lines",
        line=dict(color=c, width=2.5), showlegend=False,
    ))
    if len(td) > 1:
        fig.add_trace(go.Scatter(
            x=[td["cx"].iloc[0]], y=[td["cy"].iloc[0]], mode="markers",
            name="Start", marker=dict(color=BRAND, size=11), showlegend=True))
        fig.add_trace(go.Scatter(
            x=[td["cx"].iloc[-1]], y=[td["cy"].iloc[-1]], mode="markers",
            name="End", marker=dict(color=INK, size=11), showlegend=True))
    layout = _light_layout("Trajectory")
    layout["yaxis"] = {**layout["yaxis"], "autorange": "reversed",
                       "showgrid": False, "showticklabels": False}
    fig.update_layout(**layout)
    return fig


def heatmap_fig(tracks_df, track_id, color):
    if tracks_df is None or tracks_df.empty or "cx" not in tracks_df.columns:
        return _blank_fig("Activity zones")
    td = tracks_df[tracks_df["track_id"] == track_id]
    rgb = _rgb(color)
    fig = go.Figure(go.Histogram2d(
        x=td["cx"], y=td["cy"],
        colorscale=[[0, "#F5F5F5"], [0.4, f"rgba({rgb},0.45)"], [1, color]],
        showscale=False, nbinsx=25, nbinsy=18,
    ))
    layout = _light_layout("Activity zones")
    layout["plot_bgcolor"] = "#F5F3EC"
    layout["yaxis"] = {**layout["yaxis"], "autorange": "reversed",
                       "showgrid": False, "showticklabels": False}
    fig.update_layout(**layout)
    return fig


def speed_fig(speed_df, track_id, sprint_thresh):
    if (speed_df is None or speed_df.empty
            or "speed_px_per_sec" not in speed_df.columns
            or "track_id" not in speed_df.columns):
        return _blank_fig("Speed over time")
    td = speed_df[speed_df["track_id"] == track_id].sort_values("frame")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=td["frame"], y=td["speed_px_per_sec"], mode="lines",
        fill="tozeroy", line=dict(color=BRAND, width=1.8),
        fillcolor="rgba(226,55,68,0.08)", showlegend=False,
    ))
    if sprint_thresh:
        fig.add_hline(y=sprint_thresh,
                      line=dict(color=OFF, width=1.5, dash="dot"),
                      annotation_text="Sprint threshold",
                      annotation_font_color=OFF, annotation_font_size=9)
    layout = _light_layout("Speed over time")
    layout["xaxis"] = {**layout["xaxis"], "showticklabels": True,
                       "title": dict(text="Frame", font=dict(size=9, color=GREY)),
                       "tickfont": dict(size=9, color=GREY)}
    layout["yaxis"] = {**layout["yaxis"],
                       "title": dict(text="px/s", font=dict(size=9, color=GREY))}
    fig.update_layout(**layout)
    return fig


def formation_pitch_fig(formation, territorial):
    formation = formation or {}
    territorial = territorial or {}
    fw = float(territorial.get("frame_w", 640) or 640)
    fh = float(territorial.get("frame_h", 360) or 360)
    fig = go.Figure()

    dom = territorial.get("dominance_grid")
    if dom is not None:
        dom = np.asarray(dom, dtype=float)
        if dom.ndim == 2 and dom.size:
            rows_d, cols_d = dom.shape
            cw, ch = fw / cols_d, fh / rows_d
            for ri in range(rows_d):
                for ci in range(cols_d):
                    v = float(dom[ri, ci])
                    if abs(v) > 0.08:
                        c = TA if v > 0 else TB
                        fig.add_shape(
                            type="rect", layer="below",
                            x0=ci * cw, y0=ri * ch,
                            x1=(ci + 1) * cw, y1=(ri + 1) * ch,
                            fillcolor=f"rgba({_rgb(c)},{abs(v) * 0.38:.2f})",
                            line=dict(width=0))

    for shp in _pitch_shapes(fw, fh, full=False):
        fig.add_shape(**shp)

    for key, color, name in [("team_a", TA, "Team A"), ("team_b", TB, "Team B")]:
        data = formation.get(key, {}) or {}
        pts = np.asarray(data.get("positions", []), dtype=float)
        if pts.ndim != 2 or len(pts) < 1 or pts.shape[1] < 2:
            continue
        hull = formation.get(key + "_hull")
        if hull is not None and len(pts) >= 3:
            try:
                hp = pts[hull.vertices]
                hp = np.vstack([hp, hp[0]])
                fig.add_trace(go.Scatter(
                    x=hp[:, 0], y=hp[:, 1], fill="toself", showlegend=False,
                    fillcolor=f"rgba({_rgb(color)},0.14)",
                    line=dict(color=color, width=2), hoverinfo="skip"))
            except (AttributeError, IndexError, TypeError, ValueError):
                pass
        fig.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1], mode="markers", name=name,
            marker=dict(color=color, size=16, symbol="circle",
                        line=dict(color="#FFFFFF", width=2)),
            hoverinfo="skip"))

    layout = _light_layout("Formation snapshot and territorial control", 400)
    layout.update(
        plot_bgcolor=PITCH, margin=dict(l=8, r=8, t=44, b=8),
        title=dict(text="Formation snapshot and territorial control",
                   font=dict(size=12, color=INK), x=0.5),
        xaxis=dict(range=[-fw * 0.01, fw * 1.01], showgrid=False,
                   showticklabels=False, zeroline=False, fixedrange=True),
        yaxis=dict(range=[fh * 1.04, -fh * 0.04], showgrid=False,
                   showticklabels=False, zeroline=False, fixedrange=True),
        legend=dict(orientation="h", y=1.08,
                    font=dict(color=GREY, size=11), bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_layout(**layout)
    return fig


def timeline_fig(df, col_a, col_b, title, y_label):
    if df is None or df.empty or col_a not in df.columns or col_b not in df.columns:
        return _blank_fig(title, 220)
    fig = go.Figure()
    for col, name, color in [(col_a, "Team A", TA), (col_b, "Team B", TB)]:
        s = df[col].rolling(15, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=df["frame"], y=s, name=name,
            line=dict(color=color, width=2.5),
            fill="tozeroy", fillcolor=f"rgba({_rgb(color)},0.06)",
        ))
    layout = _light_layout(title, 220)
    layout["xaxis"] = {**layout["xaxis"], "showticklabels": True,
                       "title": dict(text="Frame", font=dict(size=9, color=GREY)),
                       "tickfont": dict(size=9, color=GREY)}
    layout["yaxis"] = {**layout["yaxis"],
                       "title": dict(text=y_label, font=dict(size=9, color=GREY))}
    fig.update_layout(**layout)
    return fig


def team_heatmap_fig(tracks_df, team_id, color, title):
    if (tracks_df is None or tracks_df.empty
            or "team" not in tracks_df.columns or "cx" not in tracks_df.columns):
        return _blank_fig(title, 260)
    td = tracks_df[tracks_df["team"] == team_id]
    if td.empty:
        return _blank_fig(title, 260)
    rgb = _rgb(color)
    fig = go.Figure(go.Histogram2d(
        x=td["cx"], y=td["cy"],
        colorscale=[[0, "#F5F5F5"], [0.35, f"rgba({rgb},0.45)"], [1, color]],
        showscale=False, nbinsx=30, nbinsy=20,
    ))
    layout = _light_layout(title, 260)
    layout["plot_bgcolor"] = "#F5F3EC"
    layout["yaxis"] = {**layout["yaxis"], "autorange": "reversed",
                       "showgrid": False, "showticklabels": False}
    fig.update_layout(**layout)
    return fig


# Pipeline. The preset is passed to detection as model, image size and
# frame stride. The signature check keeps this working if the backend
# has not picked up those options yet.
def run_pipeline(video_path, output_dir, fps_override, progress_cb, preset="Fast"):
    preset_name = preset if preset in PRESETS else "Fast"
    cfg = PRESETS[preset_name]

    def rpt(p, m):
        progress_cb(p, m)

    rpt(5, "Detecting players (" + preset_name + " preset, "
        + cfg["model_name"] + ")...")
    try:
        params = inspect.signature(run_detection_and_tracking).parameters
        accepts = ("model_name" in params) or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        accepts = False
    if accepts:
        ann_vid, tracks_csv, thumb_paths = run_detection_and_tracking(
            video_path, output_dir,
            model_name=cfg["model_name"],
            imgsz=cfg["imgsz"],
            frame_stride=cfg["frame_stride"],
        )
    else:
        ann_vid, tracks_csv, thumb_paths = run_detection_and_tracking(
            video_path, output_dir)

    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = fps_override or (cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.release()

    # A reliable track should cover about 0.75 seconds of analysed
    # frames. At stride 3 on a 60 fps clip that is 15 rows; on a
    # 25 fps clip the same 15 rows would be 1.8 seconds, too strict.
    min_frames = int(max(8, min(30, round(0.75 * fps / cfg["frame_stride"]))))

    rpt(35, "Building trajectories and distance profiles...")
    summary_df, tracks_df = run_analytics(
        tracks_csv, output_dir, fps=fps, min_frames=min_frames)

    rpt(55, "Reading jersey colours and classifying teams...")
    tracks_teams, team_labels = run_team_classification(
        video_path, tracks_csv, output_dir)

    rpt(68, "Measuring speed and sprint intensity...")
    tracks_speed, speed_summary = run_speed_estimation(tracks_teams, fps)

    rpt(82, "Reading tactical patterns and key moments...")
    insights = run_tactical_insights(tracks_teams)

    rpt(97, "Assembling your match report...")
    vname = os.path.splitext(os.path.basename(tracks_csv))[0].replace("_tracks", "")

    return dict(
        video_name=vname, fps=fps,
        preset=preset_name,
        annotated_video=ann_vid,
        thumb_paths=thumb_paths,
        team_annotated_video=os.path.join(output_dir, f"{vname}_team_annotated.mp4"),
        summary_df=summary_df, tracks_df=tracks_teams,
        tracks_speed=tracks_speed, speed_summary=speed_summary,
        team_labels=team_labels,
        trajectories_png=os.path.join(output_dir, f"{vname}_trajectories.png"),
        heatmap_overall_png=os.path.join(output_dir, f"{vname}_heatmap_overall.png"),
        insights=insights,
    )


# Direct video URL download with size and file type checks.
# Returns the local temp file path. The caller deletes it afterwards.
def download_video_url(url, max_mb=500):
    import urllib.parse
    import urllib.request

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are supported.")

    allowed = (".mp4", ".mov", ".avi", ".mkv", ".webm")
    if not any(parsed.path.lower().endswith(ext) for ext in allowed):
        raise ValueError(
            "URL must point to a direct video file (" + ", ".join(allowed) + "). "
            "YouTube and other streaming sites are not supported."
        )

    max_bytes = max_mb * 1024 * 1024
    suffix = os.path.splitext(parsed.path)[-1] or ".mp4"
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix, prefix="tacticscope_url_")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TacticScope/2.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and int(cl) > max_bytes:
                raise ValueError(
                    f"File too large ({int(cl) // 1024 // 1024} MB). "
                    f"Limit: {max_mb} MB.")
            downloaded = 0
            with os.fdopen(tmp_fd, "wb") as f:
                tmp_fd = None
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        raise ValueError(f"Download exceeded {max_mb} MB limit.")
                    f.write(chunk)
    except Exception:
        if tmp_fd is not None:
            os.close(tmp_fd)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return tmp_path


for _k, _v in [("results", None), ("view", "Match Overview"), ("player", None)]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

st.html(html_top_bar())

# Sidebar only appears after an analysis, for starting a new one.
if st.session_state.results:
    with st.sidebar:
        st.html(
            '<div style="font-size:1.4rem;font-weight:750;color:'
            + BRAND + ';letter-spacing:-0.01em;">TacticScope</div>'
        )
        st.caption("Football match analysis")
        st.divider()
        loaded_name = st.session_state.results.get("video_name", "Loaded clip")
        loaded_preset = st.session_state.results.get("preset", "")
        st.markdown("**" + str(loaded_name) + "**")
        if loaded_preset:
            st.caption("Preset: " + str(loaded_preset))
        if st.button("Analyse new match", width="stretch"):
            st.session_state.results = None
            st.session_state.player = None
            st.session_state.view = "Match Overview"
            st.session_state.pop("nav_pills", None)
            st.rerun()
        st.caption("CPU inference: keep clips to 10 to 20 seconds.")


# Landing page: heading, then one analyse strip with upload, preset and
# the analyse button, then a plain row of what the tool does.
if st.session_state.results is None:
    st.html(
        '<div style="padding:34px 4px 22px;font-family:Inter,sans-serif;">'
        '<div style="font-size:2.1rem;font-weight:700;color:' + INK + ';'
        'letter-spacing:-0.02em;">Analyse your match clip</div>'
        '<div style="font-size:1rem;color:' + GREY + ';margin-top:8px;">'
        'Player tracking, team classification, speed and tactical patterns '
        'from a short football clip.</div></div>'
    )

    _, card_col, _ = st.columns([1, 3, 1])
    with card_col:
        with st.container(border=True):
            src_tab = st.radio(
                "Input method",
                ["Upload video", "Video URL"],
                horizontal=True,
                label_visibility="collapsed",
                key="landing_src",
            )

            lp_video = None
            url_tmp_path = None

            if src_tab == "Upload video":
                upl = st.file_uploader(
                    "Drop your clip here", type=["mp4", "mov", "avi"],
                    key="landing_upl",
                )
                if upl:
                    if DEMO and upl.size > DEMO_MAX_MB * 1024 * 1024:
                        st.error(
                            "This demo accepts clips up to "
                            + str(DEMO_MAX_MB) + " MB. Trim or compress "
                            "the clip and try again.")
                    else:
                        # Unique temp name: two visitors uploading a
                        # file with the same name must not collide.
                        suffix = os.path.splitext(
                            os.path.basename(upl.name))[1] or ".mp4"
                        fd, tmp = tempfile.mkstemp(
                            suffix=suffix, prefix="tacticscope_upload_")
                        with os.fdopen(fd, "wb") as f:
                            f.write(upl.read())
                        lp_video = tmp
            else:
                url_input = st.text_input(
                    "Paste a direct video URL (.mp4, .mov, .avi)",
                    placeholder="https://example.com/match_clip.mp4",
                    key="landing_url",
                )
                st.caption(
                    "Direct file links only. No YouTube or streaming "
                    "sites. Max " + str(DEMO_MAX_MB if DEMO else 500)
                    + " MB.")
                if url_input and url_input.strip():
                    st.session_state["_pending_url"] = url_input.strip()
                    lp_video = "__url__"

            st.caption(
                "Short clips work best on CPU: 10 to 20 seconds recommended, "
                "720p or higher. The first run downloads the model weights, "
                "so it takes a little longer."
            )
            if DEMO:
                st.caption(
                    "Live demo on a free shared CPU: clips up to "
                    + str(DEMO_MAX_SECONDS) + " seconds and "
                    + str(DEMO_MAX_MB) + " MB. Balanced is recommended "
                    "for whole-pitch tactical clips. Fast suits close-up "
                    "broadcast clips but can miss far-side players. "
                    "Analysis takes a while here, that is the free tier, "
                    "not a hang.")

            st.markdown("**Analysis speed**")
            # Demo defaults to Balanced: at Fast's image size 640 the
            # far-side players in a whole-pitch clip are a few pixels
            # wide and mostly missed, which reads as a broken demo.
            # Locally Fast stays the default for laptop speed.
            preset_choice = st.radio(
                "Analysis speed",
                PRESET_NAMES,
                index=PRESET_NAMES.index("Balanced") if DEMO else 0,
                horizontal=True,
                label_visibility="collapsed",
                key="landing_preset",
            )
            preset_boxes = ""
            for name in PRESET_NAMES:
                cfg = PRESETS[name]
                border = BRAND if name == preset_choice else LINE
                tint = "#EEF4EE" if name == preset_choice else "#FFFFFF"
                preset_boxes += (
                    '<div style="flex:1;min-width:150px;background:' + tint + ';border:1px solid ' + border + ';'
                    'border-radius:10px;padding:12px 14px;">'
                    '<div style="font-size:0.95rem;font-weight:650;color:' + INK + ';">'
                    + name + '</div>'
                    '<div style="font-size:0.8rem;color:' + GREY + ';line-height:1.55;'
                    'margin-top:4px;">'
                    + cfg["model_name"] + '<br>'
                    + "Image size " + str(cfg["imgsz"]) + '<br>'
                    + "Frame stride " + str(cfg["frame_stride"]) + '<br>'
                    + cfg["note"] + '</div></div>'
                )
            st.html(
                '<div style="display:flex;gap:12px;flex-wrap:wrap;'
                'font-family:Inter,sans-serif;margin:4px 0 8px;">'
                + preset_boxes + '</div>'
            )
            if preset_choice == "Quality":
                st.caption(
                    "Quality uses the larger yolov8s model at image size "
                    "1280. Expect it to be slow on a CPU without a GPU, "
                    "so keep the clip short."
                )

            fps_col, go_col = st.columns([2, 1], gap="medium")
            with fps_col:
                fps_lp = st.number_input(
                    "FPS override (leave 0 for auto-detect)",
                    0.0, 120.0, 0.0, 1.0, key="landing_fps",
                )
            fps_val_lp = fps_lp if fps_lp > 0 else None
            with go_col:
                st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
                go_btn = st.button(
                    "Analyse match", type="primary",
                    disabled=not lp_video, width="stretch", key="landing_go",
                )

            if go_btn and lp_video:
                bar = st.progress(0, text="Starting...")
                try:
                    if lp_video == "__url__":
                        pending_url = st.session_state.get("_pending_url", "")
                        if not pending_url:
                            raise ValueError(
                                "No URL found. Paste a URL and try again.")
                        bar.progress(2, text="Downloading video...")
                        lp_video = download_video_url(
                            pending_url,
                            max_mb=DEMO_MAX_MB if DEMO else 500)
                        url_tmp_path = lp_video

                    if DEMO:
                        duration = clip_duration_seconds(lp_video)
                        if duration and duration > DEMO_MAX_SECONDS:
                            raise ValueError(
                                "This demo analyses clips up to "
                                + str(DEMO_MAX_SECONDS) + " seconds; "
                                "yours is about "
                                + str(int(round(duration)))
                                + " seconds. Trim it and try again, or "
                                "run TacticScope locally for longer clips.")

                    output_dir = (
                        tempfile.mkdtemp(prefix="tacticscope_out_")
                        if DEMO else os.path.join("data", "output"))
                    st.session_state.results = run_pipeline(
                        lp_video, output_dir, fps_val_lp,
                        lambda p, m: bar.progress(p, text=m),
                        preset=preset_choice,
                    )
                    st.session_state.view = "Match Overview"
                    st.session_state.player = None
                    st.session_state.pop("nav_pills", None)
                    bar.empty()
                except Exception as e:
                    import traceback
                    bar.empty()
                    st.session_state.results = None
                    st.error(str(e))
                    with st.expander("Full traceback"):
                        st.code(traceback.format_exc())
                finally:
                    if url_tmp_path and os.path.exists(url_tmp_path):
                        try:
                            os.remove(url_tmp_path)
                        except OSError:
                            pass
                if st.session_state.results:
                    st.rerun()

    st.html(html_section_head("What it does"))
    feat_cols = st.columns(4, gap="medium")
    features = [
        ("Detection", "YOLOv8 finds players in each analysed frame."),
        ("Tracking", "ByteTrack keeps a stable ID for each player across frames."),
        ("Team classification", "Jersey colours split players into two teams."),
        ("Tactical insights", "Formation, territory, pressing and key moments."),
    ]
    for col, (title, text) in zip(feat_cols, features):
        with col:
            st.html(
                '<div style="background:#FFFFFF;border:1px solid ' + LINE + ';'
                'border-radius:12px;padding:16px;box-shadow:0 1px 3px rgba(0,0,0,0.05);'
                'font-family:Inter,sans-serif;">'
                '<div style="font-size:0.95rem;font-weight:650;color:' + INK + ';">'
                + title + '</div>'
                '<div style="font-size:0.85rem;color:' + GREY + ';line-height:1.55;'
                'margin-top:4px;">' + text + '</div></div>'
            )
    st.html(html_footer())
    st.stop()


# Results. Everything below reads from the pipeline output dict.
R = st.session_state.results
summary = R.get("summary_df")
tracks = R.get("tracks_df")
speed_df = R.get("tracks_speed")
speed_sum = R.get("speed_summary")
insights = R.get("insights") or {}
fps_r = float(R.get("fps") or 25.0)

if summary is None:
    summary = pd.DataFrame()
if tracks is None:
    tracks = pd.DataFrame()
if speed_df is None:
    speed_df = pd.DataFrame()
if speed_sum is None:
    speed_sum = pd.DataFrame()

if summary.empty or tracks.empty or "track_id" not in summary.columns:
    st.html(html_section_head("Match report"))
    st.info("No players were tracked in this clip. Try a clearer or longer clip, "
            "or the Balanced preset.")
    st.html(html_footer())
    st.stop()

for col in ["num_frames", "total_pixel_distance"]:
    if col not in summary.columns:
        summary[col] = 0

speed_cols = ["avg_speed_px_s", "top_speed_px_s", "sprint_count"]
if "track_id" in speed_sum.columns:
    keep = ["track_id"] + [c for c in speed_cols if c in speed_sum.columns]
    merged_all = summary.merge(speed_sum[keep], on="track_id", how="left")
else:
    merged_all = summary.copy()
for col in speed_cols:
    if col not in merged_all.columns:
        merged_all[col] = 0
    merged_all[col] = merged_all[col].fillna(0)

if "team" in tracks.columns and "track_id" in tracks.columns:
    team_s = tracks.groupby("track_id")["team"].first()
else:
    team_s = pd.Series(dtype=float)
merged_all["team"] = merged_all["track_id"].map(team_s).fillna(-1).astype(int)

# If the backend marks reliable tracks, headline numbers and the roster
# use those, and the raw count is shown in the match meta line.
n_raw = len(merged_all)
has_reliable = "is_reliable" in merged_all.columns
reliable_note = ""
if has_reliable:
    rel = merged_all["is_reliable"]
    if rel.dtype == object:
        rel_mask = rel.isin([True, "True", "true", 1, "1"])
    else:
        rel_mask = rel.fillna(False).astype(bool)
    n_reliable = int(rel_mask.sum())
    if 0 < n_reliable < n_raw:
        merged = merged_all[rel_mask].copy()
        reliable_note = (str(n_reliable) + " reliable tracks shown out of "
                         + str(n_raw) + " detected")
    elif n_reliable == 0:
        merged = merged_all.copy()
        reliable_note = ("No tracks met the reliability cut, showing all "
                         + str(n_raw) + " tracks")
    else:
        merged = merged_all.copy()
else:
    n_reliable = n_raw
    merged = merged_all.copy()

if merged.empty:
    st.html(html_section_head("Match report"))
    st.info("No usable player tracks in this clip. Try a clearer or longer clip.")
    st.html(html_footer())
    st.stop()

# Pitch and profiles use the same track set as the roster.
if "track_id" in tracks.columns:
    tracks_shown = tracks[tracks["track_id"].isin(merged["track_id"])]
    if tracks_shown.empty:
        tracks_shown = tracks
else:
    tracks_shown = tracks

roles = detect_player_roles(tracks_shown, merged)
if roles:
    n_a = sum(1 for r in roles.values() if "Team A" in r)
    n_b = sum(1 for r in roles.values() if "Team B" in r)
    n_ref = sum(1 for r in roles.values() if "Referee" in r)
else:
    n_a = int((merged["team"] == 0).sum())
    n_b = int((merged["team"] == 1).sum())
    n_ref = int((merged["team"] == 2).sum())

total_f = int(tracks["frame"].max()) + 1 if "frame" in tracks.columns else 0
dur = round(total_f / fps_r, 1) if fps_r else 0

if len(speed_sum) and "sprint_threshold_px_s" in speed_sum.columns:
    thresh_vals = speed_sum["sprint_threshold_px_s"].dropna()
    s_thresh = float(thresh_vals.iloc[0]) if len(thresh_vals) else 0
else:
    s_thresh = 0

awards = compute_awards(merged)


def _safe_max(series):
    val = series.max()
    if val is None or (isinstance(val, float) and np.isnan(val)) or val == 0:
        return 1.0
    return float(val)


def _score(row):
    dm = _safe_max(merged["total_pixel_distance"])
    sm = _safe_max(merged["top_speed_px_s"])
    km = _safe_max(merged["sprint_count"])
    return ((row["total_pixel_distance"] / dm) * 0.4
            + (row["top_speed_px_s"] / sm) * 0.4
            + (row["sprint_count"] / km) * 0.2)


merged["_sc"] = merged.apply(_score, axis=1)
mvp_row = merged.loc[merged["_sc"].idxmax()]
mvp_id = int(mvp_row["track_id"])


def player_score(row):
    # Combined score shown on the score pill, scaled to 5.
    return min(5.0, max(0.0, float(row["_sc"]) * 5))


# Average pitch position per player, as fractions, for card visuals.
pos_map = {}
if {"track_id", "cx", "cy"}.issubset(tracks_shown.columns) and not tracks_shown.empty:
    max_cx = float(tracks_shown["cx"].max()) or 1.0
    max_cy = float(tracks_shown["cy"].max()) or 1.0
    avg_pos = tracks_shown.groupby("track_id").agg(
        cx=("cx", "mean"), cy=("cy", "mean"))
    for tid, row in avg_pos.iterrows():
        pos_map[int(tid)] = (float(row["cx"]) / max_cx, float(row["cy"]) / max_cy)

if (st.session_state.player is None
        or int(st.session_state.player) not in set(merged["track_id"].astype(int))):
    st.session_state.player = mvp_id

meta_parts = [str(dur) + "s clip", str(total_f) + " frames",
              f"{fps_r:.0f} fps"]
if R.get("preset"):
    meta_parts.append(str(R["preset"]) + " preset")
if "shot_id" in tracks.columns:
    n_shots = int(tracks["shot_id"].dropna().nunique())
    if n_shots > 1:
        meta_parts.append(str(n_shots) + " camera shots")
if reliable_note:
    meta_parts.append(reliable_note)

# View chips
NAV = ["Match Overview", "Player Explorer", "Team Battle",
       "Tactical Story", "Full Roster"]
try:
    view = st.pills("View", NAV, default=st.session_state.view,
                    key="nav_pills", label_visibility="collapsed")
except (AttributeError, TypeError):
    view = st.selectbox("View", NAV,
                        index=NAV.index(st.session_state.view),
                        label_visibility="collapsed")
if view and view != st.session_state.view:
    st.session_state.view = view
V = st.session_state.view


# View 1: Match Overview
if V == "Match Overview":
    st.html(html_match_hero(n_a, n_b, n_ref, R.get("video_name", "Clip"),
                            meta_parts))

    thumbs = [p for p in R.get("thumb_paths", []) if os.path.exists(p)]
    if not thumbs:
        # Fallback only: look next to this run's annotated video, never
        # in a shared folder another visitor's run may have written to.
        ann_dir = os.path.dirname(R.get("annotated_video") or "")
        thumb_dir = os.path.join(ann_dir, "thumbs") if ann_dir else ""
        vname_r = R.get("video_name", "")
        if os.path.isdir(thumb_dir) and vname_r:
            import glob
            thumbs = sorted(glob.glob(
                os.path.join(thumb_dir, f"{vname_r}_thumb_*.jpg")))
    if thumbs:
        st.html(html_section_head("Match preview",
                                  "Key frames extracted from the clip"))
        thumb_cols = st.columns(len(thumbs), gap="small")
        fstep = total_f // max(len(thumbs), 1)
        for i, (col, path) in enumerate(zip(thumb_cols, thumbs)):
            with col:
                approx_sec = round((fstep * i) / fps_r, 1) if fps_r else 0
                # Embed as data URI: Streamlit Cloud media serving
                # breaks st.image paths the same way it broke
                # st.video (see annotated clip embed below).
                with open(path, "rb") as thumb_file:
                    thumb_b64 = base64.b64encode(
                        thumb_file.read()).decode("ascii")
                st.html(
                    '<img src="data:image/jpeg;base64,' + thumb_b64
                    + '" style="width:100%;height:auto;display:block;'
                    + 'border-radius:10px;" alt="Key frame around '
                    + str(approx_sec) + 's">')
                st.caption("Around " + str(approx_sec) + "s")

    col_l, col_r = st.columns([6, 4], gap="large")

    with col_l:
        st.html(html_section_head(
            "Match story",
            "Built from the tracking numbers, with no guesswork added"))
        story = match_story(insights)
        if story:
            for color, team, text in story:
                st.html(html_story_card(color, team, text))
        else:
            st.info("Not enough tactical data in this clip to build a match story.")

        st.html(html_section_head("Key moments",
                                  "Tactical transitions detected during the clip"))
        st.html(html_key_moments(insights.get("key_moments", [])[:6]))

    with col_r:
        st.html(html_section_head(
            "Match MVP",
            "Highest combined distance, speed and sprint score"))
        st.html(html_player_card(
            mvp_id, int(team_s.get(mvp_id, -1)),
            float(mvp_row["total_pixel_distance"]),
            float(mvp_row["top_speed_px_s"]),
            int(mvp_row["sprint_count"]),
            awards.get(mvp_id, []), mvp=True,
            role=roles.get(mvp_id, ""),
            score=player_score(mvp_row),
            pos=pos_map.get(mvp_id),
        ))

        st.html(html_section_head("Annotated clip",
                                  "YOLOv8 detections with ByteTrack IDs"))
        vid_path = R.get("annotated_video", "")
        if vid_path and os.path.exists(vid_path):
            with open(vid_path, "rb") as vf:
                vid_bytes = vf.read()
            # Bypass st.video: on Streamlit Cloud, Streamlit
            # 1.60.0 with starlette 1.10.0 throws ASGI exceptions
            # in media serving ("Expected ASGI message
            # 'http.response.start', but got 'http.response.body'")
            # through the gzip middleware, for both in-memory
            # bytes and filesystem path, so a valid H.264 clip
            # shows "Unable to play media". Embedding the clip as
            # a base64 data URI in a plain HTML5 video element
            # avoids the media route entirely. Revert to st.video
            # once that upstream bug is fixed. The size cap keeps
            # the page payload sane, since base64 inflates the
            # file by about a third; larger clips use the
            # Download button below instead.
            embed_cap = 15 * 1024 * 1024
            if len(vid_bytes) <= embed_cap:
                encoded = base64.b64encode(vid_bytes).decode("ascii")
                st.html(
                    '<video controls playsinline preload="metadata" '
                    'style="width:100%;height:auto;display:block;'
                    'border-radius:12px;background:#000000;" '
                    'src="data:video/mp4;base64,' + encoded + '">'
                    '</video>')
            else:
                st.caption(
                    "Annotated clip is "
                    + str(round(len(vid_bytes) / (1024 * 1024), 1))
                    + " MB, too large to embed here. Use the "
                    "Download button below to watch it.")
            # The file itself is always one tap away, embedded
            # player or not.
            st.download_button(
                "Download annotated clip",
                data=vid_bytes,
                file_name=os.path.basename(vid_path),
                mime="video/mp4",
                key="download_annotated_clip",
            )
        else:
            st.caption("Video not found. Re-run the analysis to generate it.")


# View 2: Player Explorer
elif V == "Player Explorer":
    st.html(html_section_head(
        "Player Explorer",
        "Select a player on the pitch to open their profile"))

    col_pitch, col_profile = st.columns([58, 42], gap="large")

    with col_pitch:
        p_fig = pitch_figure(tracks_shown)
        p_event = st.plotly_chart(p_fig, key="pitch", on_select="rerun",
                                  width="stretch")
        if p_event and hasattr(p_event, "selection"):
            pts_sel = getattr(p_event.selection, "points", []) or []
            if pts_sel:
                cd = pts_sel[0].get("customdata")
                if cd is not None:
                    try:
                        st.session_state.player = int(
                            cd[0] if hasattr(cd, "__len__") else cd)
                    except (TypeError, ValueError, IndexError):
                        pass
        st.caption("Team A in blue, Team B in navy, officials in amber. "
                   "Dot size shows activity.")

    with col_profile:
        sel = st.session_state.player
        if sel is not None and int(sel) in merged["track_id"].values:
            pr = merged[merged["track_id"] == int(sel)].iloc[0]
            p_t = int(team_s.get(int(sel), -1))
            p_role = roles.get(int(sel), "")
            p_c = role_color(p_role) if p_role else TCOL.get(p_t, GREY)
            st.html(html_player_card(
                int(sel), p_t,
                float(pr["total_pixel_distance"]),
                float(pr["top_speed_px_s"]),
                int(pr["sprint_count"]),
                awards.get(int(sel), []),
                mvp=(int(sel) == mvp_id),
                role=p_role,
                score=player_score(pr),
                pos=pos_map.get(int(sel)),
            ))
            mc1, mc2 = st.columns(2)
            mc1.metric("Frames active", int(pr["num_frames"]))
            mc2.metric("Avg speed", f"{float(pr['avg_speed_px_s']):.0f} px/s")
            st.plotly_chart(trajectory_fig(tracks_shown, int(sel), p_t),
                            width="stretch")
            st.plotly_chart(heatmap_fig(tracks_shown, int(sel), p_c),
                            width="stretch")
            st.plotly_chart(speed_fig(speed_df, int(sel), s_thresh),
                            width="stretch")
        else:
            st.html(
                '<div style="height:300px;display:flex;align-items:center;'
                'justify-content:center;border:1px dashed #CFCABD;'
                'border-radius:12px;font-family:Inter,sans-serif;'
                'text-align:center;color:' + GREY + ';font-size:0.92rem;">'
                'Select a player on the pitch<br>to view their profile</div>'
            )

    grid_sub = str(len(merged)) + " players, sorted by distance covered"
    if reliable_note:
        grid_sub += " · " + reliable_note
    st.html(html_section_head("All players", grid_sub))
    top_sorted = merged.sort_values("total_pixel_distance", ascending=False)
    for start in range(0, len(top_sorted), 4):
        chunk = top_sorted.iloc[start:start + 4]
        cols = st.columns(4, gap="small")
        for i, (_, pr) in enumerate(chunk.iterrows()):
            with cols[i]:
                tid = int(pr["track_id"])
                st.html(html_player_card(
                    tid, int(team_s.get(tid, -1)),
                    float(pr["total_pixel_distance"]),
                    float(pr["top_speed_px_s"]),
                    int(pr["sprint_count"]),
                    awards.get(tid, []),
                    mvp=(tid == mvp_id), compact=True,
                    role=roles.get(tid, ""),
                    score=player_score(pr),
                    pos=pos_map.get(tid),
                ))
                if st.button("Explore #" + str(tid), key=f"sel_{tid}",
                             width="stretch"):
                    st.session_state.player = tid
                    st.session_state.view = "Player Explorer"
                    st.session_state.pop("nav_pills", None)
                    st.rerun()


# View 3: Team Battle
elif V == "Team Battle":
    st.html(html_section_head("Team Battle",
                              "Head-to-head performance comparison"))

    ta_df = merged[merged["team"] == 0]
    tb_df = merged[merged["team"] == 1]

    def team_stats(df):
        return dict(
            players=len(df),
            dist=int(df["total_pixel_distance"].sum()) if len(df) else 0,
            avg_dist=int(df["total_pixel_distance"].mean()) if len(df) else 0,
            top_spd=float(df["top_speed_px_s"].max()) if len(df) else 0,
            avg_spd=float(df["avg_speed_px_s"].mean()) if len(df) else 0,
            sprints=int(df["sprint_count"].sum()) if len(df) else 0,
        )

    sa, sb = team_stats(ta_df), team_stats(tb_df)
    if sa["players"] == 0 or sb["players"] == 0:
        st.info("One team has no tracked players in this clip, so the "
                "comparison below will be one-sided.")

    badge_a = "More total distance" if sa["dist"] > sb["dist"] else ""
    badge_b = "More total distance" if sb["dist"] > sa["dist"] else ""
    hc1, hc2, hc3 = st.columns([5, 2, 5], gap="large")
    with hc1:
        st.html(html_team_card(
            "Team A", sa["players"], TA,
            f"{sa['dist']:,} px total distance · {sa['sprints']} sprint bursts",
            badge_a))
    with hc2:
        st.html(
            '<div style="height:100%;display:flex;align-items:center;'
            'justify-content:center;font-size:0.9rem;font-weight:600;color:'
            + FAINT + ';font-family:Inter,sans-serif;">vs</div>'
        )
    with hc3:
        st.html(html_team_card(
            "Team B", sb["players"], TB,
            f"{sb['dist']:,} px total distance · {sb['sprints']} sprint bursts",
            badge_b))

    st.html(html_section_head("Head-to-head stats"))
    st.html("".join([
        html_battle_bar("Total distance (px)",
                        f"{sa['dist']:,}", f"{sb['dist']:,}"),
        html_battle_bar("Avg distance per player (px)",
                        sa["avg_dist"], sb["avg_dist"]),
        html_battle_bar("Highest top speed (px/s)",
                        f"{sa['top_spd']:.0f}", f"{sb['top_spd']:.0f}"),
        html_battle_bar("Avg speed (px/s)",
                        f"{sa['avg_spd']:.0f}", f"{sb['avg_spd']:.0f}"),
        html_battle_bar("Total sprint bursts", sa["sprints"], sb["sprints"]),
    ]))

    cmp_sum = insights.get("compactness_summary", {}) or {}
    prs_sum = insights.get("pressing_summary", {}) or {}
    ca_cm = (cmp_sum.get("team_a", {}) or {}).get("mean")
    cb_cm = (cmp_sum.get("team_b", {}) or {}).get("mean")
    pa_pr = (prs_sum.get("team_a", {}) or {}).get("avg_press_dist")
    pb_pr = (prs_sum.get("team_b", {}) or {}).get("avg_press_dist")

    extra = ""
    if isinstance(ca_cm, (int, float)) and isinstance(cb_cm, (int, float)):
        extra += html_battle_bar(
            "Avg compactness (px, lower is tighter)",
            f"{ca_cm:.0f}", f"{cb_cm:.0f}", higher_better=False)
    if isinstance(pa_pr, (int, float)) and isinstance(pb_pr, (int, float)):
        extra += html_battle_bar(
            "Pressing distance (px, lower is a harder press)",
            f"{pa_pr:.0f}", f"{pb_pr:.0f}", higher_better=False)
    if extra:
        st.html(extra)

    st.html(html_section_head("Activity zones",
                              "Where each team spent their time"))
    hc_a, hc_b = st.columns(2, gap="large")
    with hc_a:
        st.plotly_chart(team_heatmap_fig(tracks_shown, 0, TA,
                                         "Team A activity zones"),
                        width="stretch")
    with hc_b:
        st.plotly_chart(team_heatmap_fig(tracks_shown, 1, TB,
                                         "Team B activity zones"),
                        width="stretch")


# View 4: Tactical Story
elif V == "Tactical Story":
    st.html(html_section_head(
        "Tactical Story",
        "Formation, territory and tactical patterns from player positions"))

    formation = insights.get("formation", {}) or {}
    territorial = insights.get("territorial", {}) or {}

    if formation:
        if territorial:
            st.plotly_chart(formation_pitch_fig(formation, territorial),
                            width="stretch")
        fc1, fc2 = st.columns(2, gap="large")
        for col, key, label, color in [(fc1, "team_a", "Team A", TA),
                                       (fc2, "team_b", "Team B", TB)]:
            data = formation.get(key, {}) or {}
            # players_counted is 0 whenever the team fell below the
            # minimum, so the honest count for the card is the
            # averaged positions themselves.
            positions = data.get("positions")
            players_visible = (len(positions) if positions is not None
                               else data.get("players_counted"))
            with col:
                st.html(html_formation_card(
                    label, color,
                    data.get("formation", ""),
                    data.get("bands", []),
                    players_visible=players_visible))
    else:
        st.info("Not enough team data in this clip to estimate formations.")

    st.html(html_section_head(
        "Match narrative",
        "What the numbers say, with no guesswork added"))
    story = match_story(insights)
    if story:
        for color, team, text in story:
            st.html(html_story_card(color, team, text))
    else:
        st.info("Not enough tactical data in this clip to build a narrative.")

    st.html(html_section_head(
        "Tactical transitions",
        "Frames where shape or pressing changed significantly"))
    st.html(html_key_moments(insights.get("key_moments", [])))

    comp_df = insights.get("compactness_df")
    press_df = insights.get("pressing_df")
    if comp_df is None:
        comp_df = pd.DataFrame()
    if press_df is None:
        press_df = pd.DataFrame()

    if not comp_df.empty and "team_a_compactness" in comp_df.columns:
        st.html(html_section_head("Compactness over time",
                                  "Lower means a tighter, more compact shape"))
        st.plotly_chart(
            timeline_fig(comp_df, "team_a_compactness", "team_b_compactness",
                         "Compactness timeline",
                         "Avg inter-player distance (px)"),
            width="stretch",
        )

    if not press_df.empty and "team_a_press" in press_df.columns:
        st.html(html_section_head(
            "Pressing intensity over time",
            "Lower means closer to opponents, so pressing harder"))
        st.plotly_chart(
            timeline_fig(press_df, "team_a_press", "team_b_press",
                         "Pressing distance timeline",
                         "Nearest opponent distance (px)"),
            width="stretch",
        )


# View 5: Full Roster
elif V == "Full Roster":
    roster_sub = str(len(merged)) + " players"
    if reliable_note:
        roster_sub += " · " + reliable_note
    roster_sub += " · Goalkeepers and the referee are labelled on each card"
    st.html(html_section_head("Full Roster", roster_sub))

    try:
        filt = st.segmented_control(
            "Filter", ["All", "Team A", "Team B", "Referee"],
            default="All", key="roster_filter")
    except AttributeError:
        filt = st.radio("Filter", ["All", "Team A", "Team B", "Referee"],
                        horizontal=True, key="roster_filter_rb")

    if filt == "All" or filt is None:
        filtered = merged
    else:
        matched_tids = [tid for tid, r in roles.items() if filt in r]
        filtered = merged[merged["track_id"].isin(matched_tids)]
    filtered = filtered.sort_values("total_pixel_distance", ascending=False)

    if filtered.empty:
        st.info("No players match this filter in the current clip.")
    for start in range(0, len(filtered), 3):
        chunk = filtered.iloc[start:start + 3]
        cols = st.columns(3, gap="medium")
        for i, (_, pr) in enumerate(chunk.iterrows()):
            with cols[i]:
                tid = int(pr["track_id"])
                st.html(html_player_card(
                    tid, int(team_s.get(tid, -1)),
                    float(pr["total_pixel_distance"]),
                    float(pr.get("top_speed_px_s", 0)),
                    int(pr.get("sprint_count", 0)),
                    awards.get(tid, []),
                    mvp=(tid == mvp_id),
                    role=roles.get(tid, ""),
                    score=player_score(pr),
                    pos=pos_map.get(tid),
                ))
                if st.button("Explore #" + str(tid), key=f"r_{tid}",
                             width="stretch"):
                    st.session_state.player = tid
                    st.session_state.view = "Player Explorer"
                    st.session_state.pop("nav_pills", None)
                    st.rerun()

st.html(html_footer())
