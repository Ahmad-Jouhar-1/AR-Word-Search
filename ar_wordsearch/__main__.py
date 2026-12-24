"""Command-line interface for the integrated AR solver."""
import argparse
from .main import run


def main():
    parser = argparse.ArgumentParser(description="Real-Time AR Word Search Solver")
    parser.add_argument("--source", default="0", help="Camera index, video, image or media directory")
    parser.add_argument("--lang", choices=("auto", "en", "ar"), default="auto")
    parser.add_argument("--words", help="UTF-8 word list (one word per line)")
    parser.add_argument("--mirror", action="store_true", help="Correct mirrored camera input")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--headless", action="store_true", help="Process media without opening a window")
    parser.add_argument("--output", help="Annotated image/video path, or directory for multiple files")
    parser.add_argument("--metrics", help="Save processing statistics as JSON")
    args = parser.parse_args()
    try:
        run(args.source, language=args.lang, words_path=args.words, mirror=args.mirror,
            debug=args.debug, headless=args.headless, output=args.output, metrics=args.metrics)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
