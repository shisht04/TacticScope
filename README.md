# TacticScope

Upload a football clip. Get player tracking, team classification, speed
analysis and tactical insights in a clean light interface.

Built with YOLOv8, ByteTrack and Streamlit. It runs on a normal laptop
CPU with no GPU and no paid services.

## What it does

| Module | What it does |
|---|---|
| Detection and tracking | YOLOv8 finds players (COCO person class), ByteTrack assigns persistent IDs |
| Team classification | K-means on jersey colour splits tracks into Team A, Team B and Officials |
| Speed estimation | Per-player speed in px/s, top speed and sprint count |
| Tactical insights | Compactness, pressing distance, territorial control, formation estimate, key moments |
| Dashboard | Five views: Match Overview, Player Explorer, Team Battle, Tactical Story, Full Roster |

The interface uses a pitch green and warm paper palette: a dark green
header band with a pitch-line mark, flat white cards with thin borders,
chips for the five views and player cards with a pitch-position visual,
title, team and role line, score pill and stats row. Team A is blue,
Team B navy and officials amber in every chart.

## Screenshots

Interface preview on an 18 second tactical-camera sample clip. The
counts visible in these screenshots are from that preview run only:
the measured results from the shipped pipeline on the same clip are in
Sample numbers below.

### Home

Upload a clip, pick a CPU preset, analyse.

![Home](assets/home.png)

### Match Overview

Match report, key frames from the clip, match story, MVP card and the
annotated clip.

![Match Overview](assets/match-overview.png)

### Player Explorer

Average player positions on the pitch, with the selected player's card,
trajectory, activity zones and speed chart.

![Player Explorer](assets/player-explorer.png)

### Player Deep Dive

Per-player trajectory, activity-zone heatmap and speed over time with
the sprint threshold marked.

![Player Deep Dive](assets/player-deepdive.png)

### Team Battle

Head-to-head comparison: distance, top speed, sprints, compactness and
pressing distance.

![Team Battle](assets/team-battle.png)

### Tactical Story

Estimated formation and territorial control from average player
positions, plus the match narrative.

![Tactical Story](assets/tactical-story.png)

### Compactness and Pressing Over Time

How each team's shape and pressing distance changed frame by frame.

![Compactness and Pressing Over Time](assets/compactness-timeline.png)

### Full Roster

Every reliable track as a player card, filterable by team or referee.

![Full Roster](assets/full-roster.png)

## Live demo

Live demo: [tacticscope.streamlit.app](https://tacticscope.streamlit.app/)

The demo runs on Streamlit Community Cloud's free tier: a small
shared CPU with no GPU. It sleeps after a period without visitors,
so the first load can take a minute or two while it wakes up, and
analysis is slower than on a laptop. Demo limits keep it usable for
everyone: clips up to 30 seconds and 50 MB, Fast or Balanced preset
only. For longer clips or the Quality preset, run it locally with
the quick start below.

## Quick start

```bash
git clone https://github.com/shisht04/TacticScope.git
cd TacticScope

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` and upload a short clip. On CPU, 10 to 20
seconds at 720p or higher is the sweet spot. The first run downloads the
model weights, so it takes a little longer.

## CPU presets

Whole-pitch clips make players small: far-side players can be a few
pixels wide at 720p. No preset drops the detection image size below
640, because a smaller input would miss those players entirely. The
frame stride does the speed work instead.

| Preset | Model | Image size | Frame stride | Notes |
|---|---|---|---|---|
| Fast (default) | yolov8n | 640 | 3 | Recommended for most laptops |
| Balanced | yolov8n | 960 | 3 | Larger input helps find small far-side players, slower |
| Quality | yolov8s | 1280 | 2 | Larger model at full detail, slow on CPU, keep the clip short |

Stride 3 on a 60 fps clip still tracks at 20 fps. On a 25 to 30 fps
clip it gives roughly 8 to 10 fps, which is enough for distance and
speed trends. These presets were chosen for a Ryzen 5 5500U class
laptop with 16 GB RAM and no dedicated GPU: Fast for everyday use,
Balanced when far-side players are being missed, Quality only for
short clips where you can wait.

## How the numbers are kept honest

Earlier versions reported inflated figures on broadcast footage (over
150 tracked "players", a 1-1-1 formation, absurd top speeds). The
causes were camera cuts creating new track IDs, speed computed across
frame gaps, and formation bands that were equal-sized by construction.
v2.1 fixes those specific problems:

- **Scene cuts:** a histogram change detector records a `shot_id` per
  detection. Speed and distance never accumulate across a cut.
- **Gap-aware speed and distance:** steps use the real time between
  frames, the foot point of the box instead of its centre, and steps
  that imply impossible speed are rejected instead of counted.
- **Track cleaning:** very short tracks (crowd flicker, brief false
  detections) are flagged `is_reliable = False` and kept out of
  headline counts and the roster. The UI shows reliable tracks out of
  total detected, so nothing is hidden.
- **Formation:** average positions over a frame window, split into
  thirds along the pitch axis. The axis is picked automatically
  (side-on view versus behind-the-goal view). With too few players
  visible the answer is "unknown", not an invented formation.
- **Team colours:** jersey pixels are filtered in HSV space to drop
  grass green and very dark or washed-out pixels, the median colour is
  used instead of the mean, and clustering fits on long tracks first
  so short noisy tracks cannot drag the centres.
- **Crowd filter:** detections whose feet sit above a configurable
  pitch-top line (`pitch_top_frac`, default 0.28 of frame height) are
  ignored, since the stands fill the top of most broadcast frames. The
  default was measured from a sample clip where the pitch top edge
  moved from 0.48 to 0.30 of frame height as the camera zoomed, so a
  fixed line is a compromise: tune it per clip, or set it to 0 to
  disable.

## Sample numbers

I ran the live demo on 17 December 2026 with the Balanced preset
(yolov8n, image size 960, every third frame). The clip is 18
seconds long, 1280x720, taken from a tactical camera at a
second-half kickoff. The full pitch is visible, which makes it a
hard clip: players on the far side are only a few pixels wide, so
some of them get missed.

| Metric | What I got |
|---|---|
| Reliable tracks | 18 out of 30 detected |
| Team split | Team A 10, Team B 7, plus the referee |
| Formation estimate | Team A ~2-1-5, Team B ~2-2-3 |
| Average speed | Team A 7.1 px/s, Team B 6.5 px/s |
| Territory | Team A 53%, Team B 47% |
| Time taken | Around 1.5 to 3 minutes on the free shared CPU |

A few things to keep in mind. Speed is in pixels per second, not
km/h. The camera moves during the clip and I have not calibrated
the pitch, so converting it to km/h would just be making up a
number. The formation is also only an estimate from average player
positions, not the actual formation the teams lined up in.

An older version of this README had a table with inflated numbers
from a long broadcast clip, things like 150+ tracked players. Those
numbers were wrong, so I removed them. I would rather publish
smaller numbers that I can actually reproduce.

To reproduce on a laptop with the dependencies installed, upload a
short clip in the app, or run the pipeline directly:

```bash
python src/detect_and_track.py --video data/videos/sample_18s.mp4 --model_name yolov8n.pt --imgsz 960 --conf 0.35 --frame_stride 3 --pitch_top_frac 0.28
python src/analytics.py --csv data/output/sample_18s_tracks.csv
python src/speed_estimator.py --csv data/output/sample_18s_tracks.csv --fps 42
python src/team_classifier.py --video data/videos/sample_18s.mp4 --csv data/output/sample_18s_tracks.csv
```

## Project structure

```
tacticscope/
  app.py                   Streamlit app, all five views
  requirements.txt         Runtime dependencies, CPU-only PyTorch
  requirements-dev.txt     Test-only dependencies (pytest)
  packages.txt             System packages for Streamlit Cloud (libGL, ffmpeg)
  .streamlit/config.toml   Light theme
  assets/                  README screenshots of the current UI
  tests/
    test_units.py          Synthetic unit tests, no video or ML stack needed
    test_pipeline.py       End-to-end tests, need a sample clip and output
    check_v2.py            Manual smoke-test script
  data/
    videos/                Input clips (gitignored)
    output/                Generated files (gitignored)
  src/
    detect_and_track.py    YOLOv8 + ByteTrack, scene cuts, pitch filter
    track_utils.py         Shared step rules for speed and distance
    analytics.py           Distance, trajectories, heatmaps, track cleaning
    team_classifier.py     Jersey colour k-means
    speed_estimator.py     Speed and sprint detection
    tactical_insights.py   Compactness, pressing, territory, formation
```

## Running tests

Unit tests use synthetic data only and need just numpy, pandas, scipy
and matplotlib:

```bash
python -m pytest tests/test_units.py -v
# or without pytest:
python -m unittest tests.test_units -v
```

They cover gap-aware speed (a teleport after a gap must not become a
speed spike), distance across gaps and cuts, formation unknown with
few players, a synthetic 4-4-2 layout on both pitch axes, track
cleaning, jersey colour filtering and the pitch filter. GitHub Actions
runs them on every push and pull request.

The pipeline tests need real output first and skip cleanly without it:

```bash
python src/detect_and_track.py --video data/videos/sample.mp4
python -m pytest tests/test_pipeline.py -v
```

## Tech stack

- Detection: Ultralytics YOLOv8 (COCO person class), yolov8n by default
- Tracking: ByteTrack via `model.track()`
- Clustering: scikit-learn KMeans, k=3 (Team A, Team B, Officials)
- Dashboard: Streamlit with Plotly charts
- Speed and distance: pixel units, gap-aware, with impossible jumps
  rejected. Real-world km/h would need homography pitch calibration.

## Known limitations

- **ID switches:** occlusion or crossing paths can reset a player's
  track ID. There is no appearance-based re-identification yet, so one
  player can still appear as two tracks on longer clips.
- **Pixel units and camera movement:** speed and distance are in
  pixels, and a panning or zooming broadcast camera moves every
  position on screen. Treat the numbers as relative comparisons within
  one clip, not as real-world measurements.
- **Team classifier:** works best when kits differ clearly. Similar
  kits (for example light blue versus dark blue) rely on the lightness
  difference, and neon goalkeeper kits plus a black referee kit can
  confuse the officials cluster.
- **Crowd:** the pitch-top filter and short-track cleaning reduce
  stand detections, but side stands sit low in the frame and some
  crowd tracks can still get through on wide shots.
- **CPU speed:** detection is the slow part. Keep clips to 10 to 20
  seconds on CPU and use the Fast preset first.

## Future work

Appearance-based re-identification (ReID) is the main unsolved problem:
matching detections to tracks by what the player looks like, not just
box overlap, would cut ID switches and the inflated track counts they
cause. A lightweight colour-histogram stitching pass over fragmented
tracks is the planned first step before any heavier ReID model. Other
candidates: ball detection with a possession estimate, homography
calibration for real km/h on fixed-camera footage, and a PDF match
report export. None of these are implemented yet.

---

Made by shisht
