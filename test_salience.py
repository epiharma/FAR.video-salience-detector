import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import unittest

import numpy as np

from salience import Config, Detector, RawRGBStream


def image(value=70):
    return np.full((54, 96, 3), value, dtype=np.uint8)


def moving(n=16):
    for i in range(n):
        frame = image()
        frame[15:37, 2 * i:2 * i + 24] = 220
        yield i / 30, frame


class DetectorTests(unittest.TestCase):
    def test_static_and_warmup(self):
        outputs = list(Detector().push((i / 30, image()) for i in range(10)))
        self.assertEqual(outputs[0].status, "warmup")
        self.assertTrue(all(o.score == 0 and not o.active for o in outputs))

    def test_motion_cut_and_flash_are_distinct(self):
        stream = Detector()
        stream.process(image(), 0)
        box = image()
        box[12:38, 40:70] = 210
        motion = stream.process(box, 1 / 30)
        self.assertTrue(motion.active and motion.event == "start" and not motion.cut)
        a, b, c, d = motion.region
        self.assertTrue(a < c and b < d)
        self.assertGreaterEqual(a, 0.3)
        self.assertLessEqual(c, 0.8)

        stream.reset()
        stream.process(image(), 0)
        flash = stream.process(image(130), 1 / 30)
        self.assertTrue(flash.illumination_shift)
        self.assertFalse(flash.cut)
        self.assertEqual(flash.score, 0)

        stream.reset()
        blue = np.broadcast_to(np.array([0, 0, 200], dtype=np.uint8), (54, 96, 3))
        red = np.broadcast_to(np.array([200, 0, 0], dtype=np.uint8), (54, 96, 3))
        stream.process(blue, 0)
        cut = stream.process(red, 1 / 30)
        self.assertTrue(cut.cut and cut.active)
        self.assertEqual(cut.score, 1)

    def test_chunk_partition_does_not_change_results(self):
        clip = list(moving())
        full = list(Detector().push(clip))
        d = Detector()
        joined = [r for part in ([], clip[:1], clip[1:5], [], clip[5:]) for r in d.push(part)]
        self.assertEqual(joined, full)
        self.assertEqual(list(Detector().push(clip[:7])), full[:7])

    def test_does_not_pull_next_frame_before_yield(self):
        def source():
            yield 0.0, image()
            raise AssertionError("an unavailable future frame must not be read")
        self.assertEqual(next(Detector().push(source())).index, 0)

    def test_gap_and_resolution_change_reset_baseline(self):
        d = Detector()
        d.process(image(), 0)
        out = d.process(image(140), 1)
        self.assertEqual((out.status, out.score), ("discontinuity", 0))
        out = d.process(np.zeros((12, 12, 3), dtype=np.uint8), 1.1)
        self.assertEqual((out.status, out.score), ("discontinuity", 0))

    def test_rejects_bad_frame_and_timestamp_without_advancing(self):
        d = Detector()
        d.process(image(), 0)
        for t, frame in ((0, image()), (float("nan"), image()), (1, image().astype(float))):
            with self.assertRaises(ValueError):
                d.process(frame, t)
        self.assertEqual(d.process(image(), .1).index, 1)
        with self.assertRaises(ValueError):
            Config(working_width=True)

    def test_release_ends_an_event_without_waiting_for_eof(self):
        d = Detector()
        d.process(image(), 0)
        target = image()
        target[8:38, 8:42] = 230
        scores = [d.process(target, i / 30) for i in range(1, 21)]
        self.assertEqual(scores[0].event, "start")
        self.assertEqual(sum(r.event == "end" for r in scores), 1)
        self.assertFalse(scores[-1].active)


class ByteStreamTests(unittest.TestCase):
    def test_slow_constant_rate_frames_keep_the_temporal_baseline(self):
        changed = image()
        changed[12:38, 40:70] = 210
        baseline = image().tobytes()
        frame = changed.tobytes()
        for fps in (0.1, 1.0, 4 / 3):
            with self.subTest(fps=fps):
                stream = RawRGBStream(96, 54, fps)
                first, = stream.push(baseline)
                self.assertEqual(list(stream.push(frame[:13])), [])
                second, = stream.push(frame[13:])
                self.assertEqual(first.status, "warmup")
                self.assertEqual(second.status, "ok")
                self.assertAlmostEqual(second.timestamp, 1 / fps)
                self.assertTrue(second.active)
                self.assertEqual(second.event, "start")
                stream.finish()

    def test_explicit_detector_gap_policy_is_preserved(self):
        detector = Detector(Config(gap_seconds=0.5))
        stream = RawRGBStream(96, 54, 1, detector=detector)
        first, second = stream.push(image().tobytes() * 2)
        self.assertEqual(first.status, "warmup")
        self.assertEqual(second.status, "discontinuity")

    def test_byte_partition_is_invariant_and_bounds_carry(self):
        frames = list(moving(5))
        data = b"".join(frame.tobytes() for _, frame in frames)
        stream = RawRGBStream(96, 54, 30)
        rng = np.random.default_rng(4)
        start = 0
        actual = []
        while start < len(data):
            size = int(rng.integers(1, 9000))
            actual.extend(stream.push(data[start:start + size]))
            start += size
        stream.finish()
        self.assertEqual(actual, list(Detector().push(frames)))
        self.assertEqual(len(stream._buffer), 96 * 54 * 3)

    def test_truncated_frame_and_closed_stream(self):
        s = RawRGBStream(2, 2, 30)
        self.assertEqual(list(s.push(b"123")), [])
        with self.assertRaisesRegex(ValueError, "truncated"):
            s.finish()
        with self.assertRaisesRegex(ValueError, "closed"):
            list(s.push(b""))

    def test_one_push_yields_before_processing_the_next_complete_frame(self):
        s = RawRGBStream(2, 2, 30)
        pending = s.push(bytes(24))
        self.assertEqual(next(pending).index, 0)
        self.assertEqual(s._index, 1)
        self.assertEqual(next(pending).index, 1)
        self.assertEqual(list(pending), [])
        s.finish()

    def test_cli_emits_before_stdin_closes(self):
        entry = Path(__file__).with_name("stream_cli.py")
        with subprocess.Popen(
            [sys.executable, str(entry), "--width", "4", "--height", "3", "--fps", "30"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as proc:
            replies = queue.Queue()
            reader = threading.Thread(target=lambda: replies.put(proc.stdout.readline()), daemon=True)
            reader.start()
            try:
                # The frame arrives in two chunks, and no EOF or next frame is sent.
                proc.stdin.write(bytes(7))
                proc.stdin.flush()
                proc.stdin.write(bytes(29))
                proc.stdin.flush()
                result = json.loads(replies.get(timeout=8))
                self.assertEqual(result["index"], 0)
                self.assertEqual(result["status"], "warmup")
                self.assertIsNone(proc.poll())
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout=8), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                reader.join(timeout=8)


if __name__ == "__main__":
    unittest.main()
