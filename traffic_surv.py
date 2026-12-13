"""Autonomous traffic monitoring with YOLO + DeepSORT.

Detects vehicles, tracks them with persistent IDs, and estimates direction
and (camera-relative) speed. Heavy dependencies (torch / ultralytics /
opencv / deep-sort-realtime) are imported lazily inside ``main()`` so that
``--help`` and the pure helper functions stay fast and importable without
the ML stack installed.

Examples:
    python traffic_surv.py                              # webcam
    python traffic_surv.py --source traffic.mp4         # video file
    python traffic_surv.py --source 0 --detect-every 2  # detect every 2nd frame
    python traffic_surv.py --source traffic.mp4 --no-display --max-frames 300
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass

# COCO labels Ultralytics actually returns. Note: "motorcycle", not
# "motorbike" -- the original label list never matched, silently dropping
# every motorbike detection.
VEHICLE_LABELS = {"bicycle", "car", "motorcycle", "bus", "truck"}

# Fallback COCO class ids (bicycle=1, car=2, motorcycle=3, bus=5, truck=7)
# used only if ``model.names`` comes back in an unexpected shape.
COCO_VEHICLE_IDS = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class TrackState:
    """Per-vehicle state kept between frames (bounded via prune_memory)."""

    cx: int
    cy: int
    last_frame: int
    speed: float = 0.0  # px/s, EMA-smoothed
    direction: str = "NA"
    observations: int = 1
    flagged: bool = False  # already saved a violation snapshot


def vehicle_class_ids(names):
    """Map COCO class id -> label for vehicle classes only.

    ``names`` may be a dict ``{id: label}`` (Ultralytics) or a list of labels
    indexed by class id. Returns ``{}`` if nothing matches.
    """
    if isinstance(names, dict):
        items = names.items()
    else:
        items = enumerate(names)
    return {int(cid): str(label) for cid, label in items if str(label) in VEHICLE_LABELS}


def extract_detections(rows, id_to_label):
    """Convert bulk detector rows to DeepSORT detections.

    ``rows`` is an iterable of ``[x1, y1, x2, y2, conf, cls]`` (the single
    ``boxes.data`` transfer from Ultralytics, instead of per-box tensor
    indexing). Returns ``[([x, y, w, h], conf, label), ...]`` filtered to
    vehicle classes in ``id_to_label``.
    """
    detections = []
    for x1, y1, x2, y2, conf, cls in rows:
        label = id_to_label.get(int(cls))
        if label is None:
            continue
        x1i, y1i = int(x1), int(y1)
        w = int(x2) - x1i
        h = int(y2) - y1i
        if w <= 0 or h <= 0:
            continue
        detections.append(([x1i, y1i, w, h], float(conf), label))
    return detections


def centre_of(left, top, right, bottom):
    """Centre of an ``ltrb`` box."""
    return (left + right) // 2, (top + bottom) // 2


def update_track_state(memory, track_id, cx, cy, frame_idx, fps, alpha=0.35, deadzone=2):
    """Update speed/direction for one track; returns its TrackState.

    Speed is displacement * fps / frame-gap (px/s, camera-relative) with
    EMA smoothing, so it stays correct when frames are skipped or the
    source fps differs from the original hard-coded ``dist * 2``.
    """
    state = memory.get(track_id)
    if state is None:
        state = TrackState(cx=cx, cy=cy, last_frame=frame_idx)
        memory[track_id] = state
        return state

    dx = cx - state.cx
    dy = cy - state.cy
    gap = max(1, frame_idx - state.last_frame)
    instantaneous = math.hypot(dx, dy) * fps / gap
    if state.observations == 1:
        state.speed = instantaneous
    else:
        state.speed = alpha * instantaneous + (1.0 - alpha) * state.speed

    if abs(dy) >= abs(dx):
        state.direction = "DOWN" if dy > deadzone else "UP" if dy < -deadzone else "NA"
    else:
        state.direction = "RIGHT" if dx > deadzone else "LEFT" if dx < -deadzone else "NA"

    state.cx, state.cy = cx, cy
    state.last_frame = frame_idx
    state.observations += 1
    return state


def prune_memory(memory, frame_idx, max_age):
    """Drop states for tracks unseen for more than ``max_age`` frames.

    Without this the per-vehicle dict grows forever in a long-running
    stream. Returns the number of entries removed.
    """
    stale = [tid for tid, s in memory.items() if frame_idx - s.last_frame > max_age]
    for tid in stale:
        del memory[tid]
    return len(stale)


def write_snapshot(frame, directory, track_id, cv2):
    """Save one JPEG snapshot (quality 80, not default 95) per flagged track."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"vehicle_{track_id}_{time.time():.2f}.jpg")
    ok = cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return path if ok else None


def parse_source(value):
    """``"0"`` -> webcam index 0; anything else stays a path/URL string."""
    text = str(value).strip()
    return int(text) if text.isdigit() else text


def resolve_device(requested=None, half=None):
    """Pick ``(device, use_half)``. Auto = CUDA device 0 if available else CPU.

    Half precision is only used on CUDA (it is slower/unsupported on CPU).
    torch is imported lazily; if unavailable we fall back to CPU.
    """
    if requested is not None:
        cuda = requested != "cpu"
    else:
        try:
            import torch

            cuda = torch.cuda.is_available()
        except Exception:
            cuda = False
    device = requested if requested is not None else ("0" if cuda else "cpu")
    use_half = cuda and (True if half is None else half)
    return device, use_half


def build_parser():
    p = argparse.ArgumentParser(description="YOLO + DeepSORT traffic monitoring")
    p.add_argument("--source", default="0", help="Webcam index (default %(default)s), video path, or URL")
    p.add_argument("--model", default="yolov8n.pt", help="Ultralytics weights (default %(default)s)")
    p.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size (smaller = faster)")
    p.add_argument("--device", default=None, help="e.g. 0, cpu (auto-detected by default)")
    p.add_argument("--half", dest="half", action="store_true", default=None, help="FP16 on CUDA")
    p.add_argument("--no-half", dest="half", action="store_false", help="Disable FP16")
    p.add_argument("--max-age", type=int, default=30, help="DeepSORT frames to keep a lost track")
    p.add_argument(
        "--detect-every",
        type=int,
        default=1,
        help="Run the detector on every Nth frame (tracker coasts in between). "
        "2-3 roughly doubles/triples throughput at some accuracy cost",
    )
    p.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (benchmarking)")
    p.add_argument("--output", default=None, help="Optional annotated output video path")
    p.add_argument("--no-display", action="store_true", help="Headless: no window (faster, server-friendly)")
    p.add_argument(
        "--speed-limit",
        type=float,
        default=None,
        help="Flag tracks faster than this (px/s, camera-dependent) and snapshot them",
    )
    p.add_argument(
        "--expected-direction",
        choices=["UP", "DOWN", "LEFT", "RIGHT"],
        default=None,
        help="Flag tracks moving any other confirmed direction and snapshot them",
    )
    p.add_argument("--violations-dir", default="violations", help="Snapshot folder (default %(default)s)")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.detect_every < 1:
        parser.error("--detect-every must be >= 1")
    if not 0.0 < args.conf < 1.0:
        parser.error("--conf must be between 0 and 1")
    if not 0.0 < args.iou < 1.0:
        parser.error("--iou must be between 0 and 1")
    if args.imgsz < 32:
        parser.error("--imgsz must be >= 32")
    if args.max_age < 1:
        parser.error("--max-age must be >= 1")

    # Lazy heavy imports: --help / unit tests never touch the ML stack.
    import cv2
    from deep_sort_realtime.deepsort_tracker import DeepSort
    from ultralytics import YOLO

    device, use_half = resolve_device(args.device, args.half)

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: could not open source {args.source!r}", file=sys.stderr)
        cap.release()
        return 2
    if isinstance(source, int):
        # Live cameras: smallest buffer = lowest display latency.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not 0 < fps <= 240:
        fps = 30.0

    model = YOLO(args.model)
    id_to_label = vehicle_class_ids(getattr(model, "names", {})) or dict(COCO_VEHICLE_IDS)
    classes = sorted(id_to_label)  # filtered inside Ultralytics, not in Python

    tracker = DeepSort(max_age=args.max_age)
    memory = {}
    seen_ids = set()

    writer = None
    if args.output:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        writer = cv2.VideoWriter(
            args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            print(f"Warning: output {args.output!r} not writable, disabling", file=sys.stderr)
            writer = None

    show = not args.no_display
    draw = show or writer is not None  # annotation is wasted CPU in pure headless-stats mode
    print(
        f"Source={args.source!r} fps={fps:g} device={device} half={use_half} "
        f"detect_every={args.detect_every} classes={sorted(set(id_to_label.values()))}"
    )

    frame_idx = 0
    fps_ema = 0.0
    print_every = 60
    try:
        while True:
            started = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            if (frame_idx - 1) % args.detect_every == 0:
                results = model.predict(
                    frame,
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    classes=classes,
                    device=device,
                    half=use_half,
                    verbose=False,
                )[0]
                boxes = results.boxes
                rows = boxes.data.cpu().numpy() if len(boxes) else []
                detections = extract_detections(rows, id_to_label)
            else:
                detections = []  # tracker coasts on its Kalman prediction

            tracks = tracker.update_tracks(detections, frame=frame)

            if frame_idx % 30 == 0:
                prune_memory(memory, frame_idx, args.max_age)

            active = 0
            for track in tracks:
                if not track.is_confirmed():
                    continue
                active += 1
                left, top, right, bottom = (int(v) for v in track.to_ltrb())
                cx, cy = centre_of(left, top, right, bottom)
                state = update_track_state(memory, track.track_id, cx, cy, frame_idx, fps)
                seen_ids.add(track.track_id)

                violated = (
                    args.speed_limit is not None and state.speed > args.speed_limit
                ) or (
                    args.expected_direction is not None
                    and state.observations > 3
                    and state.direction not in ("NA", args.expected_direction)
                )
                if violated and not state.flagged:
                    state.flagged = True
                    path = write_snapshot(frame, args.violations_dir, track.track_id, cv2)
                    if path:
                        print(f"violation snapshot: {path} (id={track.track_id})")

                if draw:
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    text = f"ID:{track.track_id} {int(state.speed)}px/s {state.direction}"
                    cv2.putText(
                        frame, text, (left, max(12, top - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2,
                    )

            if draw:
                hud = f"FPS:{fps_ema:.1f} Active:{active} Seen:{len(seen_ids)}"
                cv2.putText(
                    frame, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
                )

            if writer is not None:
                writer.write(frame)

            elapsed = time.perf_counter() - started
            if elapsed > 0:
                instant = 1.0 / elapsed
                fps_ema = instant if fps_ema == 0 else 0.9 * fps_ema + 0.1 * instant

            if not show and frame_idx % print_every == 0:
                print(
                    f"frames={frame_idx} fps={fps_ema:.1f} active={active} "
                    f"unique_seen={len(seen_ids)} tracked_states={len(memory)}"
                )

            if show:
                cv2.imshow("Autonomous Traffic Monitoring", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    print(f"Done: frames={frame_idx} unique_vehicles={len(seen_ids)} avg_fps={fps_ema:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
