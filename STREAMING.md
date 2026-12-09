# FAR Video Salience Detector

A causal, CPU-only detector for **visual change**: localized motion, abrupt shot transitions, and approximately uniform exposure shifts. It produces one record per complete frame. It never waits for the complete chunk, video, or event to score a frame.

This is a low-level visual signal for FAR, not an object detector or a claim about what is semantically important in a scene.

## Quick start

Python 3.12:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

With FFmpeg, try a paced, synthetic live source:

```sh
ffmpeg -hide_banner -loglevel error -re -f lavfi -i testsrc2=size=320x180:rate=15 \
  -t 5 -pix_fmt rgb24 -threads:v 1 -f rawvideo -flush_packets 1 pipe:1 \
  | python stream_cli.py --width 320 --height 180 --fps 15
```

For a real stream, replace the FFmpeg source with your input and pass the decoded output's actual size and fixed frame rate to the adapter. FFmpeg may buffer for demuxing, decoding, or frame reordering; the detector adds no future-frame lookahead. Packed RGB24 over stdin is not an encoded-video parser. For variable frame rate, feed decoded frames and their actual presentation timestamps through the Python API instead of the raw adapter's synthetic clock.

## Streaming API

```python
from salience import Detector

detector = Detector()
# decoded_chunks yields chunks of (presentation_time_seconds, RGB_uint8_ndarray)
for chunk in decoded_chunks:
    for result in detector.push(chunk):
        consume(result)  # Runs before the detector asks for another frame.
```

A chunk can be a list or a lazy iterable; drain one iterator before starting another. Use one detector per stream. Presentation timestamps must strictly increase across chunks. A resolution change or timestamp gap over 0.75 s flushes the temporal baseline, not video; the next frame becomes the new reference. Calling `reset()` explicitly starts a new stream from index 0.

If your transport splits **raw bytes** across arbitrary boundaries, use `RawRGBStream(width, height, fps)`, call `push(bytes_chunk)` for each packet, and consume the returned iterator. A packet can contain part of one frame or many frames; complete frames are emitted immediately. `finish()` only verifies that no partial frame was left: it does not produce delayed results. Consume each iterator sequentially and keep its input valid until it is drained. Results are not accumulated by the detector. The default raw adapter preserves the baseline at slow declared frame rates (including 1 fps and below). Raw timestamps are synthetic: a wall-clock stall cannot be detected from RGB24 bytes. An explicitly supplied detector keeps its own gap configuration.

### Output

- `score` and `motion`: heuristic scores in [0, 1], not probabilities. `score` can stay high briefly after a strong change.
- `cut`: a broad frame change plus a shift in the color distribution. `illumination_shift`: a nearly uniform additive shift; it is suppressed instead of producing a motion alarm.
- `active` and `event`: hysteretic state and optional `start` / `end` edge. A long signal can therefore emit only two events while still providing a score at every frame. There is deliberately no artificial `end` at EOF.
- `region`: normalized bounds of the strongest coarse motion tile when measured; no object localization guarantee.
- `status`: `warmup`, `ok`, or `discontinuity`; consumers should not treat zero on warmup/discontinuity as evidence of a stable scene.

## Design and verification

1. Sample a fixed grid of at most 96×54 by default, preserving aspect ratio. Keep only the previous sampled RGB frame, sampling indices, and a few scalars.
2. Remove median global brightness change before computing tile activity. Compare the most active tiles with a robust background floor tracked with an elapsed-time exponential update. Compare coarse histograms only when changes are distributed enough to resemble a cut.
3. Use a fast decay and two hysteresis thresholds. The byte adapter retains one fixed-size raw frame buffer even if input chunks vary in size; it never queues the whole clip. Processing can backpressure its caller naturally.

The tests cover static scenes, localized motion, exposure steps, cuts, gaps, resets, chunk and prefix invariance, partial raw frames, and receipt of a flushed CLI result **while the producer's stdin is still open**. They are synthetic functional checks, not accuracy validation on natural video. Camera pans, parallax, compression, similar-color cuts and nonuniform illumination can confuse these heuristics; the next step is a labeled varied-video benchmark with separate motion, illumination, and shot-change examples.
