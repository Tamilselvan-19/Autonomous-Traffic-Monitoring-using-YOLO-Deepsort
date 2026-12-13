"""Pure-helper tests: no torch / cv2 / ultralytics install required."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import traffic_surv as ts


class TestVehicleClassIds(unittest.TestCase):
    def test_motorcycle_matches_regression(self):
        # Original code checked "motorbike"; Ultralytics COCO says "motorcycle".
        names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
        ids = ts.vehicle_class_ids(names)
        self.assertEqual(ids, {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"})

    def test_list_names(self):
        self.assertEqual(ts.vehicle_class_ids(["person", "car"]), {1: "car"})

    def test_no_match(self):
        self.assertEqual(ts.vehicle_class_ids({0: "person"}), {})


class TestExtractDetections(unittest.TestCase):
    def test_xyxy_to_xywh_filter_and_labels(self):
        id_to_label = {2: "car", 3: "motorcycle"}
        rows = [
            [10.9, 20.1, 110.9, 220.1, 0.91, 2],   # car
            [0, 0, 50, 50, 0.99, 0],               # person -> dropped
            [5, 5, 5, 40, 0.8, 3],                 # zero width -> dropped
            [30, 30, 90, 130, 0.5, 3],             # motorcycle
        ]
        dets = ts.extract_detections(rows, id_to_label)
        self.assertEqual(
            dets,
            [([10, 20, 100, 200], 0.91, "car"), ([30, 30, 60, 100], 0.5, "motorcycle")],
        )

    def test_empty(self):
        self.assertEqual(ts.extract_detections([], {2: "car"}), [])


class TestCentreAndSpeed(unittest.TestCase):
    def test_centre(self):
        self.assertEqual(ts.centre_of(100, 50, 200, 150), (150, 100))

    def test_speed_is_fps_scaled_not_times_two(self):
        mem = {}
        ts.update_track_state(mem, 1, 100, 100, frame_idx=1, fps=30)
        state = ts.update_track_state(mem, 1, 100, 110, frame_idx=2, fps=30)
        # 10 px in 1 frame at 30 fps = 300 px/s (old code reported 10 * 2 = 20)
        self.assertAlmostEqual(state.speed, 300.0)
        self.assertEqual(state.direction, "DOWN")

    def test_speed_gap_and_smoothing(self):
        mem = {}
        ts.update_track_state(mem, 1, 0, 0, frame_idx=1, fps=30)
        ts.update_track_state(mem, 1, 0, 10, frame_idx=2, fps=30)  # 300 px/s
        # 20 px in a 2-frame gap at 30 fps = 300 px/s instantaneous;
        # EMA with alpha=0.35 over previous 300 stays 300.
        state = ts.update_track_state(mem, 1, 0, 30, frame_idx=4, fps=30)
        self.assertAlmostEqual(state.speed, 300.0)

    def test_direction_dominant_axis(self):
        mem = {}
        ts.update_track_state(mem, 1, 100, 100, frame_idx=1, fps=30)
        state = ts.update_track_state(mem, 1, 130, 102, frame_idx=2, fps=30)
        self.assertEqual(state.direction, "RIGHT")
        state = ts.update_track_state(mem, 1, 130, 103, frame_idx=3, fps=30)
        self.assertEqual(state.direction, "NA")  # inside deadzone

    def test_prune_evicts_stale_only(self):
        mem = {}
        ts.update_track_state(mem, 1, 0, 0, frame_idx=1, fps=30)
        ts.update_track_state(mem, 2, 0, 0, frame_idx=50, fps=30)
        removed = ts.prune_memory(mem, frame_idx=50, max_age=30)
        self.assertEqual(removed, 1)
        self.assertEqual(list(mem), [2])


class TestResolveDevice(unittest.TestCase):
    def test_explicit_cpu_never_half(self):
        self.assertEqual(ts.resolve_device("cpu", half=True), ("cpu", False))

    def test_explicit_cuda_half_default(self):
        self.assertEqual(ts.resolve_device("0", half=None), ("0", True))
        self.assertEqual(ts.resolve_device("0", half=False), ("0", False))


class TestParseSourceAndArgs(unittest.TestCase):
    def test_parse_source(self):
        self.assertEqual(ts.parse_source("0"), 0)
        self.assertEqual(ts.parse_source("traffic.mp4"), "traffic.mp4")

    def test_defaults(self):
        args = ts.build_parser().parse_args([])
        self.assertEqual(args.source, "0")
        self.assertEqual(args.detect_every, 1)
        self.assertIsNone(args.speed_limit)

    def test_detect_every_rejected_in_main(self):
        # main() validates via parser.error -> SystemExit before ML imports.
        with self.assertRaises(SystemExit):
            ts.main(["--detect-every", "0"])


class TestWriteSnapshot(unittest.TestCase):
    def test_writes_once_with_quality_param(self):
        calls = {}

        class FakeCv2:
            IMWRITE_JPEG_QUALITY = 1

            @staticmethod
            def imwrite(path, frame, params):
                calls["path"] = path
                calls["params"] = params
                return True

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "violations")
            path = ts.write_snapshot("FRAME", out_dir, 7, FakeCv2)
            self.assertTrue(os.path.isdir(out_dir))
            self.assertTrue(path.endswith(".jpg"))
            self.assertIn("vehicle_7_", os.path.basename(path))
            self.assertEqual(calls["params"], [1, 80])


if __name__ == "__main__":
    unittest.main()
