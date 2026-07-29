#!/usr/bin/env python3
"""Demo 2: Windows simulator for the Orange Pi ROS2 vision-node logic.

This entry point uses the same embedded parameters, detector modes, tracking,
validity rules, and single annotated view as the Orange Pi ROS2 mode. Keyboard
input replaces the ROS2 /land_air/vision_mode subscription, while terminal JSON
shows the equivalent /fine_data and /land_air/vision_status payloads.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2

from vision_target import (
    Detection,
    MODE_HIGH,
    MODE_LOW,
    MODE_TRANSITION,
    TargetDetector,
    config_value,
    draw_overlay,
    embedded_config,
    set_config_value,
    validate_config,
)


MODE_NAMES = {
    0: "OFF",
    1: MODE_HIGH,
    2: MODE_TRANSITION,
    3: MODE_LOW,
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Orange Pi vision-node logic on Windows with a USB camera"
        )
    )
    parser.add_argument("--camera", type=int, default=1, help="USB camera index")
    parser.add_argument("--width", type=int, default=640, help="Capture width")
    parser.add_argument("--height", type=int, default=480, help="Capture height")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS")
    parser.add_argument(
        "--max-segments",
        type=int,
        default=80,
        help=(
            "Maximum Hough line segments used by cross detection; "
            "lower is faster"
        ),
    )
    parser.add_argument(
        "--mode",
        type=int,
        choices=(0, 1, 2, 3),
        default=0,
        help="Initial mode: 0 OFF, 1 HIGH, 2 TRANSITION, 3 LOW",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Do not open the annotated camera window",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames; 0 runs until Q/Esc or window close",
    )
    parser.add_argument(
        "--record-raw",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Record camera frames without overlays (MP4 by default, "
            "or MJPG when PATH ends in .avi)"
        ),
    )
    return parser.parse_args(argv)


def open_windows_camera(
    camera_index: int,
    width: int,
    height: int,
    fps: int,
) -> Tuple[cv2.VideoCapture, str]:
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    backend_name = "DirectShow"
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(camera_index, cv2.CAP_ANY)
        backend_name = "Auto fallback"
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            "Cannot open camera index {} with DirectShow or automatic backend".format(
                camera_index
            )
        )

    capture.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"),
    )
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture, backend_name


class RosEquivalentLogger:
    """Throttle terminal output while preserving ROS2 message semantics."""

    def __init__(self, interval_seconds: float):
        self.interval_seconds = interval_seconds
        self.last_time = 0.0
        self.last_state = None

    def update(
        self,
        mode_value: int,
        result: Detection,
        frame_shape: Sequence[int],
        fps: float,
    ) -> None:
        now = time.monotonic()
        state = (
            mode_value,
            result.valid,
            result.track_state,
            result.source,
            result.reason,
        )
        if state == self.last_state and now - self.last_time < self.interval_seconds:
            return

        fine_data = None
        if result.valid:
            dx, dy = result.dx_dy(frame_shape)
            if dx is not None and dy is not None:
                fine_data = [int(dx), int(dy)]
        payload = {
            "vision_status": [
                mode_value,
                1 if result.valid else 0,
                int(round(max(0.0, min(1.0, result.confidence)) * 1000.0)),
            ],
            "fine_data": fine_data,
            "mode_name": MODE_NAMES[mode_value],
            "track_state": result.track_state,
            "source": result.source,
            "reason": result.reason,
            "fps": round(fps, 1),
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        self.last_state = state
        self.last_time = now


def off_result() -> Detection:
    return Detection(
        mode="OFF",
        valid=False,
        reason="vision_off",
        track_state="OFF",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config = embedded_config()
    set_config_value(config, "camera.index", args.camera)
    set_config_value(config, "camera.width", args.width)
    set_config_value(config, "camera.height", args.height)
    set_config_value(config, "camera.fps", args.fps)
    set_config_value(config, "camera.backend", "dshow")
    set_config_value(
        config,
        "cross.max_segments",
        max(2, args.max_segments),
    )
    validate_config(config)
    cv2.setNumThreads(4)

    try:
        capture, backend_name = open_windows_camera(
            args.camera,
            args.width,
            args.height,
            args.fps,
        )
    except Exception as error:
        print("Camera error: {}".format(error), file=sys.stderr)
        return 3

    detector = TargetDetector(config)
    logger = RosEquivalentLogger(
        float(config_value(config, "logging.interval_seconds"))
    )
    mode_value = int(args.mode)
    window_name = "UAV Target Vision - Demo 2"
    frame_count = 0
    read_failures = 0
    fps = 0.0
    raw_writer: Optional[cv2.VideoWriter] = None

    print(
        "Camera opened: index={} backend={} actual={}x{} reported_fps={:.1f}".format(
            args.camera,
            backend_name,
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            capture.get(cv2.CAP_PROP_FPS),
        ),
        flush=True,
    )
    print(
        "Demo 2 mirrors Orange Pi logic. Keys: 0=OFF 1=HIGH "
        "2=TRANSITION 3=LOW Q/Esc=quit",
        flush=True,
    )

    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, args.width, args.height)

    try:
        while True:
            started = time.perf_counter()
            ok, frame = capture.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures == 1 or read_failures % 10 == 0:
                    print(
                        "Camera frame read failure {}".format(read_failures),
                        file=sys.stderr,
                        flush=True,
                    )
                if read_failures >= 10:
                    capture.release()
                    try:
                        capture, backend_name = open_windows_camera(
                            args.camera,
                            args.width,
                            args.height,
                            args.fps,
                        )
                        read_failures = 0
                        print(
                            "Camera reopened using {}".format(backend_name),
                            flush=True,
                        )
                    except Exception as error:
                        print("Camera reopen failed: {}".format(error), file=sys.stderr)
                        return 4
                continue
            read_failures = 0
            frame_count += 1

            if args.record_raw is not None:
                if raw_writer is None:
                    output_path = args.record_raw.expanduser().resolve()
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    frame_height, frame_width = frame.shape[:2]
                    use_avi = output_path.suffix.lower() == ".avi"
                    raw_writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(
                            *("MJPG" if use_avi else "mp4v")
                        ),
                        max(1.0, float(args.fps)),
                        (frame_width, frame_height),
                    )
                    if not raw_writer.isOpened():
                        raw_writer.release()
                        raw_writer = None
                        raise RuntimeError(
                            "Cannot open raw recording output: {}".format(
                                output_path
                            )
                        )
                    print(
                        "Recording raw camera frames to {}".format(output_path),
                        flush=True,
                    )
                raw_writer.write(frame)

            if mode_value == 0:
                result = off_result()
            else:
                result = detector.detect(frame, MODE_NAMES[mode_value])

            instantaneous_fps = 1.0 / max(
                time.perf_counter() - started,
                1e-6,
            )
            fps = (
                instantaneous_fps
                if fps <= 0.0
                else 0.12 * instantaneous_fps + 0.88 * fps
            )
            logger.update(mode_value, result, frame.shape, fps)

            if not args.headless:
                annotated = draw_overlay(
                    frame,
                    result,
                    fps,
                    "Keys: 0 OFF  1 HIGH  2 TRANSITION  3 LOW  Q/Esc quit",
                    draw_candidate_segments=False,
                )
                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("0"), ord("1"), ord("2"), ord("3")):
                    requested_mode = int(chr(key))
                    if requested_mode != mode_value:
                        mode_value = requested_mode
                        if requested_mode == 0:
                            detector.reset()
                        print(
                            "Mode command: {} {}".format(
                                mode_value,
                                MODE_NAMES[mode_value],
                            ),
                            flush=True,
                        )
                try:
                    if cv2.getWindowProperty(
                        window_name, cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break
                except cv2.error:
                    break

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("Interrupted by user", flush=True)
    finally:
        capture.release()
        if raw_writer is not None:
            raw_writer.release()
        cv2.destroyAllWindows()
        print(
            "Camera released; processed {} frames".format(frame_count),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
