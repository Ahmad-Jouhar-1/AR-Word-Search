"""Command-line entry point for python -m ar_wordsearch."""
import argparse

from .main import run
from .T1 import TESTS_CAMERA
from .T5 import DEBUG, MIRROR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m ar_wordsearch", description="Real-Time AR Word Search Solver")
    parser.add_argument("--source", default=TESTS_CAMERA,
                        help="Camera index, video file, image or image directory")
    parser.add_argument("--lang", choices=("en", "ar"), default="en",
                        help="Puzzle language (default: en)")
    parser.add_argument("--words",
                        help="UTF-8 word list, one word per line (defaults to the sample for --lang)")
    parser.add_argument("--mirror", action="store_true", default=MIRROR,
                        help="Flip mirrored input before preprocessing")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=DEBUG,
                        help="Show the tracking, grid and occlusion diagnostics")
    args = parser.parse_args()
    run(args.source, language=args.lang, words_path=args.words,
        mirror=args.mirror, debug=args.debug)
