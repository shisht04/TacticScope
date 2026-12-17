# Unit tests for the pure-logic parts of the pipeline.
# These run with only numpy, pandas, scipy and matplotlib installed:
# no cv2, sklearn, streamlit or ultralytics. That is why the heavy
# imports in src/ are lazy.
#
# Run from the repo root with either:
#   python -m unittest tests.test_units -v
#   python -m pytest tests/test_units.py -v

import os
import sys
import unittest

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from analytics import clean_tracks, compute_distance_per_track, flag_reliable_tracks
from detect_and_track import (frame_histogram, is_on_pitch,
                              is_plausible_person_box, is_scene_cut,
                              transcode_to_h264)
from speed_estimator import compute_speed_summary, run_speed_estimation
from tactical_insights import estimate_formation
from team_classifier import (bgr_to_hsv, crop_jersey_region,
                             jersey_color_from_crop, representative_color)


def track_rows(track_id, frames, xs, y=200.0, shot_id=None, box_h=100.0):
    rows = []
    for frame, x in zip(frames, xs):
        row = {"frame": frame, "track_id": track_id,
               "x1": x - 10, "y1": y - box_h, "x2": x + 10, "y2": y,
               "cx": x, "cy": y - box_h / 2}
        if shot_id is not None:
            row["shot_id"] = shot_id
        rows.append(row)
    return rows


class TestSpeed(unittest.TestCase):
    def test_teleport_after_gap_is_not_a_speed_spike(self):
        # Walks at 5 px/frame, vanishes for 20 frames, reappears
        # 1000 px away (ID landed on another player).
        rows = track_rows(1, range(10), [100 + 5 * f for f in range(10)])
        rows += track_rows(1, range(30, 40),
                           [1100 + 5 * (f - 30) for f in range(30, 40)])
        df_speed, summary = run_speed_estimation(pd.DataFrame(rows), fps=25)
        # Real speed is 5 * 25 = 125 px/s. The jump must not appear.
        self.assertLessEqual(df_speed["speed_px_per_sec"].max(), 130)
        self.assertLessEqual(summary.iloc[0]["top_speed_px_s"], 130)

    def test_single_frame_teleport_rejected(self):
        rows = track_rows(1, range(10), [100 + 5 * f for f in range(10)])
        rows += track_rows(1, [10], [900])
        rows += track_rows(1, range(11, 20),
                           [150 + 5 * (f - 11) for f in range(11, 20)])
        df_speed, _ = run_speed_estimation(pd.DataFrame(rows), fps=25)
        self.assertLess(df_speed["speed_px_per_sec"].max(), 300)

    def test_gap_uses_real_dt(self):
        # Sampled every 5 frames, moving 100 px between samples.
        # True speed: 100 px per 0.2 s = 500 px/s, not 100 * 25.
        frames = list(range(0, 60, 5))
        rows = track_rows(1, frames, [100 + 20 * f for f in frames])
        df_speed, _ = run_speed_estimation(pd.DataFrame(rows), fps=25)
        self.assertLessEqual(df_speed["speed_px_per_sec"].max(), 510)
        self.assertGreater(df_speed["speed_px_per_sec"].max(), 300)

    def test_stationary_track_has_no_sprints(self):
        rows = track_rows(1, range(30), [100] * 30)
        _, summary = run_speed_estimation(pd.DataFrame(rows), fps=25)
        self.assertEqual(summary.iloc[0]["sprint_count"], 0)
        self.assertEqual(summary.iloc[0]["top_speed_px_s"], 0)

    def test_constant_speed_has_no_sprints(self):
        rows = track_rows(1, range(40), [100 + 4 * f for f in range(40)])
        _, summary = run_speed_estimation(pd.DataFrame(rows), fps=25)
        self.assertEqual(summary.iloc[0]["sprint_count"], 0)

    def test_foot_point_ignores_box_height_jitter(self):
        # Centre moves up and down as box height changes, feet stay put.
        rows = []
        for f in range(20):
            box_h = 100 if f % 2 == 0 else 140
            rows += track_rows(1, [f], [100], box_h=box_h)
        df_speed, summary = run_speed_estimation(pd.DataFrame(rows), fps=25)
        self.assertEqual(df_speed["speed_px_per_sec"].max(), 0)
        self.assertEqual(summary.iloc[0]["top_speed_px_s"], 0)


class TestDistance(unittest.TestCase):
    def test_gap_jump_not_counted(self):
        rows = track_rows(1, range(10), [100 + 5 * f for f in range(10)])
        rows += track_rows(1, range(30, 40),
                           [1100 + 5 * (f - 30) for f in range(30, 40)])
        summary = compute_distance_per_track(pd.DataFrame(rows))
        # 9 steps of 5 px in each stretch, jump across gap excluded.
        self.assertEqual(summary.iloc[0]["total_pixel_distance"], 90.0)
        self.assertEqual(summary.iloc[0]["rejected_steps"], 1)

    def test_shot_change_jump_not_counted(self):
        rows = track_rows(1, range(10), [100 + 5 * f for f in range(10)],
                          shot_id=0)
        rows += track_rows(1, range(10, 20),
                           [800 + 5 * (f - 10) for f in range(10, 20)],
                           shot_id=1)
        summary = compute_distance_per_track(pd.DataFrame(rows))
        self.assertEqual(summary.iloc[0]["total_pixel_distance"], 90.0)

    def test_old_csv_without_shot_or_box_columns(self):
        df = pd.DataFrame({"frame": range(5), "track_id": [1] * 5,
                           "cx": [0, 3, 6, 9, 12], "cy": [0] * 5})
        summary = compute_distance_per_track(df)
        self.assertEqual(summary.iloc[0]["total_pixel_distance"], 12.0)
        df_speed, speed_summary = run_speed_estimation(df, fps=25)
        self.assertIn("speed_px_per_sec", df_speed.columns)
        self.assertEqual(len(speed_summary), 1)


class TestTrackCleaning(unittest.TestCase):
    def test_short_tracks_dropped_and_counted(self):
        rows = track_rows(1, range(30), [100 + f for f in range(30)])
        rows += track_rows(2, range(5), [300] * 5)
        rows += track_rows(3, range(2), [500] * 2)
        df = pd.DataFrame(rows)

        cleaned, report = clean_tracks(df, min_frames=15)
        self.assertEqual(sorted(cleaned["track_id"].unique()), [1])
        self.assertEqual(report["raw_tracks"], 3)
        self.assertEqual(report["cleaned_tracks"], 1)
        self.assertEqual(report["dropped_tracks"], 2)
        self.assertEqual(report["dropped_track_ids"], [2, 3])
        self.assertEqual(report["raw_rows"], 37)
        self.assertEqual(report["cleaned_rows"], 30)
        # Original data is untouched.
        self.assertEqual(len(df), 37)

    def test_flag_reliable_tracks(self):
        rows = track_rows(1, range(30), [100] * 30)
        rows += track_rows(2, range(3), [300] * 3)
        flagged = flag_reliable_tracks(pd.DataFrame(rows), min_frames=15)
        reliable = flagged.groupby("track_id")["is_reliable"].first()
        self.assertTrue(reliable[1])
        self.assertFalse(reliable[2])

    def test_summary_marks_reliable(self):
        rows = track_rows(1, range(30), [100 + f for f in range(30)])
        rows += track_rows(2, range(3), [300] * 3)
        summary = compute_distance_per_track(pd.DataFrame(rows), min_frames=15)
        by_id = summary.set_index("track_id")
        self.assertTrue(by_id.loc[1, "is_reliable"])
        self.assertFalse(by_id.loc[2, "is_reliable"])


def formation_df(team_positions, frames=30):
    rows = []
    track_id = 0
    for team, positions in team_positions.items():
        for x, y in positions:
            track_id += 1
            for f in range(frames):
                rows.append({"frame": f, "track_id": track_id, "team": team,
                             "cx": float(x), "cy": float(y)})
    return pd.DataFrame(rows)


class TestFormation(unittest.TestCase):
    def test_unknown_with_few_players(self):
        df = formation_df({0: [(200, 200), (400, 300), (600, 200)],
                           1: [(800, 200), (600, 400), (400, 500)]})
        result = estimate_formation(df)
        self.assertEqual(result["team_a"]["formation"], "unknown")
        self.assertEqual(result["team_a"]["bands"], [])
        self.assertEqual(result["team_b"]["formation"], "unknown")
        self.assertEqual(result["team_b"]["bands"], [])

    def test_442_layout_reads_as_442(self):
        team_a = ([(60, 300)]
                  + [(220, y) for y in (120, 240, 360, 480)]
                  + [(520, y) for y in (120, 240, 360, 480)]
                  + [(820, 240), (820, 360)])
        team_b = ([(1140, 300)]
                  + [(980, y) for y in (120, 240, 360, 480)]
                  + [(680, y) for y in (120, 240, 360, 480)]
                  + [(380, 240), (380, 360)])
        result = estimate_formation(formation_df({0: team_a, 1: team_b}))
        self.assertEqual(result["team_a"]["formation"], "4-4-2")
        self.assertEqual(result["team_a"]["bands"], [4, 4, 2])
        self.assertEqual(result["team_b"]["formation"], "4-4-2")
        self.assertEqual(result["team_b"]["bands"], [4, 4, 2])
        self.assertTrue(result["team_a"]["goalkeeper_excluded"])
        self.assertEqual(result["team_a"]["players_counted"], 10)

    def test_best_frame_beats_sparse_median_frame(self):
        # Early stretch shows only 4 per team, later stretch shows
        # full 4-4-2 sides. The old median-valid-frame pick landed
        # in the sparse stretch and reported unknown; selection
        # must maximise the smaller team's visible count instead.
        team_a = ([(60, 300)]
                  + [(220, y) for y in (120, 240, 360, 480)]
                  + [(520, y) for y in (120, 240, 360, 480)]
                  + [(820, 240), (820, 360)])
        team_b = ([(1140, 300)]
                  + [(980, y) for y in (120, 240, 360, 480)]
                  + [(680, y) for y in (120, 240, 360, 480)]
                  + [(380, 240), (380, 360)])
        rows = []
        track_id = 0
        for team, positions in [(0, team_a), (1, team_b)]:
            for i, (x, y) in enumerate(positions):
                track_id += 1
                # First four tracks per team are visible throughout;
                # the rest only appear from frame 200 on.
                start = 0 if i < 4 else 200
                for f in range(start, 300):
                    rows.append({"frame": f, "track_id": track_id,
                                 "team": team, "cx": float(x),
                                 "cy": float(y)})
        result = estimate_formation(pd.DataFrame(rows))
        self.assertGreaterEqual(result["frame_used"], 200)
        self.assertEqual(result["team_a"]["formation"], "4-4-2")
        self.assertEqual(result["team_b"]["formation"], "4-4-2")

    def test_window_search_beats_best_frame_centering(self):
        # Regression: the single most visible frame is a spike.
        # Five steady players per team run throughout, five more
        # per team only appear from frame 200, and six one-frame
        # fragment tracks per team flash at frame 100. Frame 100
        # shows 11 per team, more than any later frame's 10, so
        # centring the 150-frame window there averages only the 5
        # steady players once fragments fail the min-observation
        # filter: unknown. A shifted window reaching the steady
        # stretch averages 10 per team and must be found instead.
        outfield_a = ([(220, y) for y in (120, 240, 360, 480)]
                      + [(520, y) for y in (120, 240, 360, 480)]
                      + [(820, 240), (820, 360)])
        outfield_b = ([(980, y) for y in (120, 240, 360, 480)]
                      + [(680, y) for y in (120, 240, 360, 480)]
                      + [(380, 240), (380, 360)])
        rows = []
        track_id = 0
        for team, positions in [(0, outfield_a), (1, outfield_b)]:
            for i, (x, y) in enumerate(positions):
                track_id += 1
                start = 0 if i < 5 else 200
                for f in range(start, 401):
                    rows.append({"frame": f, "track_id": track_id,
                                 "team": team, "cx": float(x),
                                 "cy": float(y)})
            for j in range(6):
                track_id += 1
                rows.append({"frame": 100, "track_id": track_id,
                             "team": team, "cx": 100.0 + 50 * j,
                             "cy": 60.0})
        result = estimate_formation(pd.DataFrame(rows))
        self.assertNotEqual(result["frame_used"], 100)
        self.assertEqual(len(result["team_a"]["positions"]), 10)
        self.assertEqual(len(result["team_b"]["positions"]), 10)
        self.assertNotEqual(result["team_a"]["formation"], "unknown")
        self.assertNotEqual(result["team_b"]["formation"], "unknown")

    def test_442_layout_along_y_for_behind_goal_view(self):
        # Same shape transposed: pitch length runs vertically.
        team_a = ([(300, 60)]
                  + [(x, 220) for x in (120, 240, 360, 480)]
                  + [(x, 520) for x in (120, 240, 360, 480)]
                  + [(240, 820), (360, 820)])
        team_b = ([(300, 1140)]
                  + [(x, 980) for x in (120, 240, 360, 480)]
                  + [(x, 680) for x in (120, 240, 360, 480)]
                  + [(240, 380), (360, 380)])
        result = estimate_formation(formation_df({0: team_a, 1: team_b}),
                                    axis="y")
        self.assertEqual(result["team_a"]["formation"], "4-4-2")
        self.assertEqual(result["team_b"]["formation"], "4-4-2")

    def test_auto_axis_picks_y_for_behind_goal_view(self):
        # Same transposed layout, no axis given: the team centroids
        # separate along y, so auto should choose y on its own. This
        # is the shape of the sample clip (near goal at the bottom,
        # far goal at the top).
        team_a = ([(300, 60)]
                  + [(x, 220) for x in (120, 240, 360, 480)]
                  + [(x, 520) for x in (120, 240, 360, 480)]
                  + [(240, 820), (360, 820)])
        team_b = ([(300, 1140)]
                  + [(x, 980) for x in (120, 240, 360, 480)]
                  + [(x, 680) for x in (120, 240, 360, 480)]
                  + [(240, 380), (360, 380)])
        result = estimate_formation(formation_df({0: team_a, 1: team_b}))
        self.assertEqual(result["axis_used"], "y")
        self.assertEqual(result["team_a"]["formation"], "4-4-2")
        self.assertEqual(result["team_b"]["formation"], "4-4-2")


class TestJerseyColour(unittest.TestCase):
    def test_hsv_conversion(self):
        hsv = bgr_to_hsv(np.array([[0, 0, 255],    # red
                                   [0, 255, 0],    # green
                                   [255, 0, 0]],   # blue
                                  dtype=float))
        np.testing.assert_allclose(hsv[:, 0], [0, 120, 240], atol=1)
        np.testing.assert_allclose(hsv[:, 1], [1, 1, 1], atol=0.01)
        np.testing.assert_allclose(hsv[:, 2], [1, 1, 1], atol=0.01)

    def test_grass_pixels_ignored(self):
        # Half grass, half red jersey. The answer should be red,
        # not a muddy average of the two.
        crop = np.zeros((40, 40, 3), dtype=np.uint8)
        crop[:, :20] = (0, 180, 0)    # grass green in BGR
        crop[:, 20:] = (0, 0, 220)    # red jersey in BGR
        colour = jersey_color_from_crop(crop)
        self.assertGreater(colour[2], 200)   # red channel
        self.assertLess(colour[1], 50)       # green channel

    def test_green_jersey_falls_back(self):
        crop = np.tile(np.array([0, 180, 0], dtype=np.uint8), (40, 40, 1))
        colour = jersey_color_from_crop(crop)
        self.assertIsNotNone(colour)
        self.assertGreater(colour[1], 150)

    def test_white_jersey_falls_back(self):
        crop = np.tile(np.array([240, 240, 240], dtype=np.uint8), (40, 40, 1))
        colour = jersey_color_from_crop(crop)
        self.assertIsNotNone(colour)
        self.assertGreater(colour.min(), 200)

    def test_representative_colour_ignores_outlier_frame(self):
        samples = [np.array([0, 0, 220], dtype=float)] * 5
        samples.append(np.array([0, 180, 0], dtype=float))  # occluded frame
        colour = representative_color(samples)
        self.assertGreater(colour[2], 200)

    def test_crop_clipped_to_frame(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        crop = crop_jersey_region(frame, -50, -20, 60, 80)
        self.assertLessEqual(crop.shape[0], 100)
        self.assertLessEqual(crop.shape[1], 100)
        crop = crop_jersey_region(frame, 500, 500, 600, 700)
        self.assertEqual(crop.size, 0)


class TestSceneCutAndBoxes(unittest.TestCase):
    def test_same_scene_is_not_a_cut(self):
        frame = np.tile(np.array([0, 160, 0], dtype=np.uint8), (200, 300, 1))
        hist = frame_histogram(frame)
        self.assertFalse(is_scene_cut(hist, frame_histogram(frame)))

    def test_different_scene_is_a_cut(self):
        pitch = np.tile(np.array([0, 160, 0], dtype=np.uint8), (200, 300, 1))
        closeup = np.tile(np.array([30, 30, 200], dtype=np.uint8), (200, 300, 1))
        self.assertTrue(is_scene_cut(frame_histogram(pitch),
                                     frame_histogram(closeup)))

    def test_tiny_crowd_box_rejected(self):
        self.assertFalse(is_plausible_person_box(0, 0, 6, 10, 1920, 1080))
        self.assertTrue(is_plausible_person_box(100, 100, 140, 220, 1920, 1080))
        # Wider than tall: merged people or a banner.
        self.assertFalse(is_plausible_person_box(0, 0, 200, 80, 1920, 1080))


    def test_pitch_region_filter(self):
        # 720p frame, default line at 0.28 * 720 = 201.6 px.
        self.assertFalse(is_on_pitch(150, 720))        # feet in the stands
        self.assertTrue(is_on_pitch(220, 720))         # far-side player
        self.assertTrue(is_on_pitch(150, 720, pitch_top_frac=0))  # disabled

    def test_far_side_small_box_kept(self):
        # Far-side player in a whole-pitch 720p view: tiny but real.
        self.assertTrue(is_plausible_person_box(600, 300, 606, 318, 1280, 720))


class TestSprintBouts(unittest.TestCase):
    def test_bout_breaks_on_frame_gap(self):
        # Slow track sets a low threshold; fast track has two bursts
        # of 2 frames separated by a gap. Neither burst is long
        # enough alone, so no sprint should be counted.
        rows = [{"frame": f, "track_id": 1, "speed_px_per_sec": 10.0}
                for f in range(100)]
        rows += [{"frame": f, "track_id": 2, "speed_px_per_sec": 100.0}
                 for f in (0, 1, 20, 21)]
        summary = compute_speed_summary(pd.DataFrame(rows))
        fast = summary[summary["track_id"] == 2].iloc[0]
        self.assertEqual(fast["sprint_count"], 0)

    def test_bout_breaks_on_shot_change(self):
        rows = [{"frame": f, "track_id": 1, "speed_px_per_sec": 10.0,
                 "shot_id": 0} for f in range(100)]
        rows += [{"frame": f, "track_id": 2, "speed_px_per_sec": 100.0,
                  "shot_id": 0 if f < 2 else 1} for f in range(4)]
        summary = compute_speed_summary(pd.DataFrame(rows))
        fast = summary[summary["track_id"] == 2].iloc[0]
        self.assertEqual(fast["sprint_count"], 0)


class TestBlueKits(unittest.TestCase):
    def test_light_and_dark_blue_stay_separate(self):
        # Light blue vs dark blue kits differ mainly in lightness.
        # The median BGR colour keeps that information, so the two
        # representative colours must be far apart even though the
        # hue is similar.
        light = np.tile(np.array([225, 190, 130], dtype=np.uint8), (30, 30, 1))
        dark = np.tile(np.array([140, 60, 20], dtype=np.uint8), (30, 30, 1))
        light_colour = jersey_color_from_crop(light)
        dark_colour = jersey_color_from_crop(dark)
        self.assertGreater(np.linalg.norm(light_colour - dark_colour), 100)
        # Neither should be mistaken for grass and filtered to nothing.
        self.assertIsNotNone(light_colour)
        self.assertIsNotNone(dark_colour)


class TestTranscodeFallback(unittest.TestCase):
    # Playback polish must never break analysis: without ffmpeg, or
    # with a missing file, the helper is a no-op returning False.
    def test_no_ffmpeg_leaves_file_untouched(self):
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "clip_annotated.mp4")
            with open(path, "wb") as f:
                f.write(b"original-bytes")
            with mock.patch("detect_and_track.shutil.which",
                            return_value=None):
                self.assertFalse(transcode_to_h264(path))
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"original-bytes")

    def test_missing_file_returns_false(self):
        self.assertFalse(transcode_to_h264("/nonexistent/clip.mp4"))


if __name__ == "__main__":
    unittest.main()
