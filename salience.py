"""Causal low-level visual salience for timestamped RGB frames and raw byte streams."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable, Iterator

import numpy as np


@dataclass(frozen=True, slots=True)
class Config:
    working_width: int = 96
    working_height: int = 54
    gap_seconds: float = 0.75
    noise_seconds: float = 2.0
    release_seconds: float = 0.15
    enter: float = 0.45
    exit: float = 0.23

    def __post_init__(self):
        if any(type(n) is not int or not 8 <= n <= 256
               for n in (self.working_width, self.working_height)):
            raise ValueError("working dimensions must be integers between 8 and 256")
        if not all(math.isfinite(x) and x > 0
                   for x in (self.gap_seconds, self.noise_seconds, self.release_seconds)):
            raise ValueError("time constants must be finite and positive")
        if not 0 <= self.exit < self.enter <= 1:
            raise ValueError("require 0 <= exit < enter <= 1")


@dataclass(frozen=True, slots=True)
class Result:
    index: int
    timestamp: float
    score: float
    motion: float
    cut: bool
    illumination_shift: bool
    active: bool
    event: str | None
    status: str
    # Normalized x0, y0, x1, y1 of the strongest tile; no object tracking.
    region: tuple[float, float, float, float] | None


class Detector:
    """One sequential stream per instance; call reset for unrelated streams."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.reset()

    def reset(self):
        self._prev = None
        self._shape = None
        self._last = None
        self._indexes = None
        self._noise = 0.0
        self._score = 0.0
        self._active = False
        self._index = 0

    @staticmethod
    def _hist_delta(x, y):
        # Mean total variation over the three 16-bin channel histograms.
        bins_x = (x.reshape(-1, 3) * 15.999).astype(np.int32)
        bins_y = (y.reshape(-1, 3) * 15.999).astype(np.int32)
        return sum(
            np.abs(np.bincount(bins_x[:, c], minlength=16)
                   - np.bincount(bins_y[:, c], minlength=16)).sum()
            for c in range(3)
        ) / (6 * len(bins_x))

    def process(self, frame: np.ndarray, timestamp: float) -> Result:
        """Consume exactly one decoded uint8 RGB frame. Timestamp is in seconds."""
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 1):
            raise ValueError("frame must be a nonempty HxWx3 uint8 RGB ndarray")
        timestamp = float(timestamp)
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("timestamp must be finite and nonnegative")
        if self._last is not None and timestamp <= self._last:
            raise ValueError("timestamps must strictly increase within a stream")

        cfg = self.config
        h, w = frame.shape[:2]
        changed_shape = self._shape is not None and self._shape != (h, w)
        if self._shape != (h, w):
            # Sample only a fixed-size, aspect-preserving grid; cache indices.
            scale = min(1.0, cfg.working_height / h, cfg.working_width / w)
            oh, ow = max(1, round(h * scale)), max(1, round(w * scale))
            ys = ((np.arange(oh) + 0.5) * h / oh).astype(np.intp)
            xs = ((np.arange(ow) + 0.5) * w / ow).astype(np.intp)
            self._indexes = (ys[:, None], xs[None, :])
            self._shape = (h, w)
        ys, xs = self._indexes
        small = frame[ys, xs].astype(np.float32) / np.float32(255)
        dt = timestamp - self._last if self._last is not None else 0.0
        initial = self._prev is None
        gap = not initial and dt > cfg.gap_seconds
        status = "warmup" if initial else "discontinuity" if gap or changed_shape else "ok"
        old_active = self._active
        motion = 0.0
        cut = illumination = False
        region = None

        if status != "ok":
            self._noise = self._score = 0.0
            self._active = False
        else:
            delta = small - self._prev
            shift = float(np.median(delta.mean(axis=2)))
            residual = np.abs(delta - shift).mean(axis=2)
            spread = float(np.mean(residual > 0.10))
            illumination = abs(shift) >= 0.09 and float(np.mean(residual)) <= 0.045
            # A large distributed change plus a color-distribution shift is cut-like.
            cut = (not illumination and spread >= 0.55
                   and self._hist_delta(small, self._prev) >= 0.32)

            gh, gw = residual.shape
            tiles = []
            ny, nx = min(6, gh), min(8, gw)
            for y in range(ny):
                a, b = y * gh // ny, (y + 1) * gh // ny
                for x in range(nx):
                    l, r = x * gw // nx, (x + 1) * gw // nx
                    tiles.append((float(residual[a:b, l:r].mean()), (l/gw, a/gh, r/gw, b/gh)))
            values = np.array([v for v, _ in tiles])
            top = np.sort(values)[-max(1, len(values) // 8):]
            contrast = float(np.mean(top) - 0.4 * np.median(values))
            motion = float(np.clip((contrast - max(0.018, 2.5 * self._noise)) / 0.16, 0, 1))
            if cut or illumination:
                motion = 0.0
            if illumination:
                self._score = 0.0
            else:
                self._score = max(1.0 if cut else motion,
                                  self._score * math.exp(-dt / cfg.release_seconds))
            if motion > 0 and not cut:
                region = max(tiles, key=lambda tile: tile[0])[1]
            if cut:
                self._noise = 0.0
            elif not illumination:
                # The floor is estimated only from the past for the current result.
                alpha = -math.expm1(-dt / cfg.noise_seconds)
                self._noise += alpha * (min(float(np.median(values)), 0.045) - self._noise)
            self._active = self._score >= (cfg.exit if old_active else cfg.enter)

        event = ("start" if self._active else "end") if self._active != old_active else None
        output = Result(self._index, timestamp, self._score, motion, cut, illumination,
                        self._active, event, status, region)
        self._prev, self._last = small, timestamp
        self._index += 1
        return output

    def push(self, frames: Iterable[tuple[float, np.ndarray]]) -> Iterator[Result]:
        """Yield one result before pulling the next frame from the chunk."""
        for timestamp, frame in frames:
            yield self.process(frame, timestamp)


class RawRGBStream:
    """Reassemble RGB24 frames from arbitrary bytes with one frame of carry."""

    def __init__(self, width: int, height: int, fps: float, detector: Detector | None = None):
        if (type(width) is not int or type(height) is not int
                or not 1 <= width <= 4096 or not 1 <= height <= 4096
                or width * height > 3840 * 2160):
            raise ValueError("raw dimensions exceed the supported frame budget")
        if not math.isfinite(fps) or not 0.1 <= fps <= 240:
            raise ValueError("fps must be finite and between 0.1 and 240")
        self.width, self.height, self.fps = width, height, fps
        if detector is None:
            defaults = Config()
            # Synthetic fixed-rate timestamps are one frame period apart, even
            # when the producer itself is slow. Leave margin for float rounding.
            detector = Detector(replace(defaults, gap_seconds=max(defaults.gap_seconds, 1.5 / fps)))
        self._detector = detector
        self._buffer = bytearray(width * height * 3)
        self._used = self._index = 0
        self._closed = False

    def push(self, chunk: bytes | bytearray | memoryview) -> Iterator[Result]:
        """Drain in order; do not interleave iterators or mutate the input while draining."""
        if self._closed:
            raise ValueError("stream is closed")
        view = memoryview(chunk).cast("B")
        at = 0
        frame_bytes = len(self._buffer)
        while at < len(view):
            n = min(frame_bytes - self._used, len(view) - at)
            self._buffer[self._used:self._used + n] = view[at:at + n]
            self._used += n
            at += n
            if self._used == frame_bytes:
                frame = np.frombuffer(self._buffer, dtype=np.uint8).reshape(self.height, self.width, 3)
                result = self._detector.process(frame, self._index / self.fps)
                self._used = 0
                self._index += 1
                yield result

    def finish(self):
        """Close the stream; reject a partial final frame, with no deferred results."""
        self._closed = True
        if self._used:
            raise ValueError(f"truncated RGB frame: {self._used} of {len(self._buffer)} bytes")
