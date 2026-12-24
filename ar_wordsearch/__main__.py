"""Command-line entry point for python -m ar_wordsearch."""
import argparse

from .main import run
from .T1 import TESTS_CAMERA
from .T5 import DEBUG, MIRROR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m ar_wordsearch", description="Real-Time AR Word Search Solver")
    parser.add_argument("--source", default=TESTS_CAMERA,
                        help="Camera index, video file, image or image directory")
    parser.add_argument("--words", default="words.txt",
                        help="UTF-8 word list with one word per line")
    parser.add_argument("--mirror", action="store_true", default=MIRROR,
                        help="Flip mirrored input before preprocessing")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=DEBUG,
                        help="Show the tracking, grid and occlusion diagnostics")
    args = parser.parse_args()
    run(args.source, words_path=args.words, mirror=args.mirror, debug=args.debug)
