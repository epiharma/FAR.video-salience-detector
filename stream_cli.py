"""Read packed RGB24 from stdin, emit one flushed JSON object per decoded frame."""
import argparse
from dataclasses import asdict
import json
import sys

from salience import RawRGBStream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=float, required=True)
    args = parser.parse_args()
    try:
        stream = RawRGBStream(args.width, args.height, args.fps)
        while data := sys.stdin.buffer.read1(65536):
            for result in stream.push(data):
                print(json.dumps(asdict(result), allow_nan=False, separators=(",", ":")), flush=True)
        stream.finish()
    except (TypeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
