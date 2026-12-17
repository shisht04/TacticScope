# Player detection and tracking with YOLOv8 plus ByteTrack
# (model.track with persist=True keeps IDs across frames).
# Writes an annotated video, thumbnails, and a tracks CSV with one
# row per detection: frame, track_id, box, centre, confidence, shot_id.
#
# shot_id increments at camera cuts, detected by comparing colour
# histograms of consecutive processed frames. Downstream speed and
# distance code refuses to count movement across a cut, because
# positions before and after a cut are not comparable.
#
# cv2 and ultralytics are imported inside the run function so the
# small helpers below can be unit tested without them.

import argparse
import csv
import math
import os
import shutil
import subprocess

import numpy as np


def frame_histogram(frame, bins=32):
    # Normalised per-channel colour histogram of a BGR frame.
    # Downsampling first keeps this cheap on full HD frames: the
    # histogram of every 4th pixel is plenty for cut detection.
    small = np.asarray(frame)[::4, ::4]
    if small.size == 0:
        return np.zeros(bins * 3)
    parts = []
    for channel in range(3):
        hist, _ = np.histogram(small[:, :, channel], bins=bins,
                               range=(0, 256))
        total = hist.sum()
        parts.append(hist / total if total else hist.astype(float))
    return np.concatenate(parts)


def histogram_distance(hist_a, hist_b):
    # 0 means identical colour mix, 1 means no overlap at all.
    return float(np.abs(hist_a - hist_b).sum() / 6.0)


def is_scene_cut(prev_hist, curr_hist, threshold=0.45):
    # Normal play changes the histogram slowly as the camera pans.
    # A cut to a close-up, replay, or different angle changes it in
    # one step. 0.45 is a starting point, not a measured constant:
    # raise it if pans trigger false cuts on a given clip.
    if prev_hist is None:
        return False
    return histogram_distance(prev_hist, curr_hist) > threshold


def is_plausible_person_box(x1, y1, x2, y2, frame_w, frame_h):
    # Mild sanity filter for crowd and background detections: a real
    # player on the pitch is taller than about 1.5% of the frame
    # height and not much wider than tall. Very wide boxes are
    # usually two people merged or a banner.
    # Minimum height stays small: in a whole-pitch tactical view at
    # 720p a far-side player is only a few pixels wide and roughly
    # 15-25 px tall, so an aggressive minimum would delete real
    # players along with the crowd flicker.
    w, h = x2 - x1, y2 - y1
    if w < 3 or h < max(10, 0.012 * frame_h):
        return False
    if w > 1.2 * h:
        return False
    return True


def is_on_pitch(y2, frame_h, pitch_top_frac=0.28):
    # Pitch-region filter: a detection whose feet (y2) sit above this
    # fraction of the frame height is in the stands, not on the
    # pitch, however person-like it looks. Whole-pitch tactical
    # views put the crowd in the top of the frame and YOLO happily
    # detects people there.
    # Default 0.28 was tuned on the sample clip (1280x720, camera
    # slowly zooming in): the pitch top edge moves from about 0.48
    # of frame height early in the clip to about 0.30 late, with
    # far-side players' feet near 0.30 at the end. A fixed line
    # cannot perfectly separate stands from pitch through a zoom:
    # 0.28 keeps the far-side players and cuts most of the stands,
    # but some crowd low in the stands early in the clip still gets
    # through, and other clips may need a different value.
    # pitch_top_frac=0 disables the filter.
    if not pitch_top_frac or pitch_top_frac <= 0:
        return True
    return y2 >= pitch_top_frac * frame_h


def _log_transcode(message):
    # Print (flushed) so hosted logs, e.g. Streamlit Community
    # Cloud, show why playback polish failed instead of failing
    # silently. The user still just gets the original file.
    print(f"[transcode] {message}", flush=True)


def transcode_to_h264(video_path, timeout=600):
    # Browsers cannot play the mp4v codec OpenCV falls back to when
    # its H.264 (avc1) encoder is missing, which is the case on
    # headless Linux hosts: the clip shows "Unable to play media".
    # If ffmpeg is on PATH, re-encode the file in place as H.264
    # (High profile, yuv420p, faststart) so it plays inline.
    # Returns True when the file was replaced. Any failure leaves
    # the original file untouched and returns False, so local runs
    # without ffmpeg behave exactly as before and analysis never
    # crashes over playback polish. Every failure path logs its
    # reason via _log_transcode for the hosted logs.
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        _log_transcode("ffmpeg not found on PATH; keeping original "
                       f"file {video_path}")
        return False
    if not os.path.exists(video_path):
        _log_transcode(f"input missing, nothing to transcode: {video_path}")
        return False
    root, ext = os.path.splitext(video_path)
    tmp_path = root + "_h264_tmp" + (ext or ".mp4")

    def build_cmd(with_level):
        cmd = [
            ffmpeg, "-y", "-i", video_path,
            "-an",
            # yuv420p needs even dimensions; trim at most one pixel.
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            # High profile is what browsers expect for H.264 in
            # mp4. Level 4.0 covers up to 1080p30; larger or
            # faster clips retry without a level cap below rather
            # than failing outright.
            "-profile:v", "high",
        ]
        if with_level:
            cmd += ["-level", "4.0"]
        cmd += ["-preset", "veryfast", "-crf", "23",
                "-movflags", "+faststart", tmp_path]
        return cmd

    for with_level in (True, False):
        try:
            result = subprocess.run(build_cmd(with_level),
                                    capture_output=True, text=True,
                                    timeout=timeout)
        except subprocess.TimeoutExpired:
            _log_transcode(f"ffmpeg timed out after {timeout}s on "
                           f"{video_path}; keeping original file")
            break
        except Exception as exc:  # e.g. ffmpeg vanished mid-run
            _log_transcode(f"ffmpeg could not run ({exc!r}); "
                           "keeping original file")
            break
        if (result.returncode == 0 and os.path.exists(tmp_path)
                and os.path.getsize(tmp_path) > 0):
            os.replace(tmp_path, video_path)
            _log_transcode(
                f"ok: {video_path} is now H.264 High profile "
                f"({'level 4.0' if with_level else 'no level cap'}), "
                f"{os.path.getsize(video_path)} bytes")
            return True
        tail = "\n".join((result.stderr or "").strip().splitlines()[-5:])
        _log_transcode(
            f"ffmpeg exit {result.returncode} "
            f"({'level 4.0' if with_level else 'no level cap'}) "
            f"on {video_path}; last stderr lines:\n{tail}")
        # Only the level-capped attempt gets a retry; a second
        # failure is final and the original file stays.
    try:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    except OSError:
        pass
    return False


def _try_reset_tracker(model):
    # Best effort: tracker internals differ between ultralytics
    # versions, so any failure here is ignored. Even without a reset,
    # the shot_id column stops downstream code trusting steps that
    # cross the cut.
    try:
        predictor = getattr(model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) or []
        for tracker in trackers:
            reset = getattr(tracker, "reset", None)
            if callable(reset):
                reset()
        return bool(trackers)
    except Exception:
        return False


def _extract_thumbnails(cv2, cap, total, thumb_dir, video_name):
    thumb_paths = []
    margin = max(1, int(total * 0.05))
    picks = [int(total * p) for p in (0.08, 0.28, 0.50, 0.72, 0.92)]
    picks = [max(margin, min(p, total - margin)) for p in picks]
    for i, fnum in enumerate(picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fnum)
        ok, frame = cap.read()
        if ok:
            path = os.path.join(thumb_dir, f"{video_name}_thumb_{i}.jpg")
            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
            thumb_paths.append(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return thumb_paths


def run_detection_and_tracking(video_path, output_dir="data/output",
                               model_name="yolov8n.pt", imgsz=640,
                               conf=0.35, frame_stride=1,
                               scene_cut_threshold=0.45,
                               pitch_top_frac=0.28):
    # model_name: yolov8n.pt is the CPU-friendly default. On a laptop
    # without a GPU, yolov8s.pt is noticeably slower per frame.
    # pitch_top_frac: detections with feet above this fraction of
    # the frame height are treated as crowd and dropped (0 disables).
    # frame_stride: process every Nth frame. CSV frame numbers stay
    # true video frame numbers, and the annotated video is written at
    # fps / frame_stride so it still plays at the right duration.
    # Returns (annotated_video_path, tracks_csv_path, thumb_paths).
    import cv2
    from ultralytics import YOLO

    frame_stride = max(1, int(frame_stride))
    os.makedirs(output_dir, exist_ok=True)
    model = YOLO(model_name)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps) or fps <= 0 or fps > 240:
        # Some containers report 0, NaN or a bogus timebase here.
        # A writer fps of 0 or thousands produces an unplayable
        # annotated clip, so fall back to a sane broadcast rate.
        print(f"Implausible container fps {fps!r}; assuming 25.",
              flush=True)
        fps = 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    thumb_dir = os.path.join(output_dir, "thumbs")
    os.makedirs(thumb_dir, exist_ok=True)
    thumb_paths = _extract_thumbnails(cv2, cap, total, thumb_dir, video_name)

    output_video_path = os.path.join(output_dir, f"{video_name}_annotated.mp4")
    output_csv_path = os.path.join(output_dir, f"{video_name}_tracks.csv")

    # avc1 (H.264) plays in the browser; mp4v is the fallback.
    writer_fps = max(1.0, fps / frame_stride)
    writer = cv2.VideoWriter(output_video_path,
                             cv2.VideoWriter_fourcc(*"avc1"),
                             writer_fps, (width, height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(output_video_path,
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 writer_fps, (width, height))

    rows = []
    shot_id = 0
    prev_hist = None
    frame_idx = 0
    processed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_stride != 0:
            frame_idx += 1
            continue

        hist = frame_histogram(frame)
        if is_scene_cut(prev_hist, hist, scene_cut_threshold):
            shot_id += 1
            _try_reset_tracker(model)
        prev_hist = hist

        results = model.track(frame, classes=[0], persist=True,
                              imgsz=imgsz, conf=conf, verbose=False)
        result = results[0]
        annotated = frame.copy()
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.cpu().numpy().astype(int)
            confs = result.boxes.conf.cpu().numpy()
            for box, track_id, box_conf in zip(boxes, track_ids, confs):
                x1, y1, x2, y2 = (float(v) for v in box)
                if not is_plausible_person_box(x1, y1, x2, y2, width, height):
                    continue
                if not is_on_pitch(y2, height, pitch_top_frac):
                    continue
                rows.append({
                    "frame": frame_idx,
                    "track_id": int(track_id),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
                    "conf": float(box_conf),
                    "shot_id": shot_id,
                })
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)),
                              (0, 255, 0), 2)
                cv2.putText(annotated, f"ID {track_id}",
                            (int(x1), max(0, int(y1) - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        writer.write(annotated)
        processed += 1
        frame_idx += 1
        if processed % 30 == 0:
            print(f"Processed {processed} frames (video frame {frame_idx})...")

    cap.release()
    writer.release()

    # The annotated clip is the one video the UI plays in the
    # browser, so make sure it is H.264 when ffmpeg is available
    # (packages.txt installs it on Streamlit Community Cloud).
    if transcode_to_h264(output_video_path):
        print("Annotated video transcoded to H.264 for browser playback.")

    fieldnames = ["frame", "track_id", "x1", "y1", "x2", "y2",
                  "cx", "cy", "conf", "shot_id"]
    with open(output_csv_path, "w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    print(f"\nDone. {processed} frames processed, {shot_id + 1} shot(s) found.")
    print(f"Annotated video: {output_video_path}")
    print(f"Tracking data:   {output_csv_path}")
    return output_video_path, output_csv_path, thumb_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--output_dir", default="data/output")
    parser.add_argument("--model_name", "--model", dest="model_name",
                        default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--scene_cut_threshold", type=float, default=0.45)
    parser.add_argument("--pitch_top_frac", type=float, default=0.28,
                        help="Drop detections with feet above this fraction "
                             "of frame height (crowd in the stands). 0 disables.")
    args = parser.parse_args()
    run_detection_and_tracking(
        args.video, args.output_dir, model_name=args.model_name,
        imgsz=args.imgsz, conf=args.conf, frame_stride=args.frame_stride,
        scene_cut_threshold=args.scene_cut_threshold,
        pitch_top_frac=args.pitch_top_frac)
