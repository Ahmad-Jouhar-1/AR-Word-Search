"""Start the desktop solver and load recognition resources once."""
from pathlib import Path

import cv2

from .B1 import DEFAULT_ARABIC_TEMPLATES, load_b1_resources, process_pipeline, run_b1
from .T1 import TESTS_CAMERA, save_snapshot
from .T3 import DEFAULT_TEMPLATES, format_word_results, load_templates, load_words
from .T4 import T4VideoSource, run_t4
from .T5 import DEBUG, MIRROR, LiveOcclusion, T5Renderer, fit_preview_size, window_is_open
from .arabic_font import ArabicWordFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_resources(language, words_path=None):
    if language == "ar":
        if words_path is None:
            words_path = PROJECT_ROOT / "Examples" / "Arabic" / "ar_words.txt"
        return load_b1_resources(words_path, PROJECT_ROOT / DEFAULT_ARABIC_TEMPLATES)
    if language != "en":
        raise ValueError(f"Unsupported puzzle language: {language}")
    templates, template_holes = load_templates(PROJECT_ROOT / DEFAULT_TEMPLATES)
    return {
        "templates": templates,
        "template_holes": template_holes,
        "words": load_words(PROJECT_ROOT / "words.txt" if words_path is None else words_path),
    }


def run(source=TESTS_CAMERA, *, language="en", words_path=None, mirror=MIRROR, debug=DEBUG):
    """Use one T1 input, one set of recognition resources and one AR window."""
    if hasattr(cv2, "currentUIFramework") and not cv2.currentUIFramework():
        raise RuntimeError("The live window needs desktop opencv-python, not a headless build.")

    t3_resources = load_resources(language, words_path)
    word_font = ArabicWordFont() if language == "ar" else None
    stage = "B1" if language == "ar" else "T3"

    with T4VideoSource(source) as video:
        media = video._source
        if not media.is_image:
            # T4 owns tracking and invokes the selected recognizer.
            occ = LiveOcclusion()
            view = T5Renderer(mask_fn=occ, word_font=word_font)
            return run_t4(video, t3_resources=t3_resources, view=view,
                          mirror=mirror, debug=debug,
                          recognize=run_b1 if language == "ar" else None)

        # A still image has no temporal voting or tracking.
        window = "AR Word Search"
        view = T5Renderer(word_font=word_font)
        show_binary = False
        frame = None
        print("N/P next/previous | B binary | D debug | M mirror | R reset | S snapshot | Q or Esc quit")
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        try:
            while True:
                if frame is None:
                    frame = video.read()
                    if frame is None:
                        raise RuntimeError(f"Cannot read {media.name}")
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    pipeline_result = process_pipeline(frame, t3_resources=t3_resources)
                    grid = pipeline_result["t2"]
                    recognition = pipeline_result["t3"]
                    words = []
                    if recognition is not None:
                        words = format_word_results(recognition["word_results"])
                    timings = pipeline_result["timings_ms"]
                    timing = (f'T1 {timings["T1"]:.1f} ms  T2 {timings["T2"]:.1f} ms  '
                              f'{stage} {timings["T3"]:.1f} ms')
                    view.reset()

                if show_binary:
                    output = cv2.cvtColor(pipeline_result["t1"]["binary"], cv2.COLOR_GRAY2BGR)
                else:
                    output = view.render(frame, grid, words, state="IMAGE",
                                         valid=grid is not None, debug=debug, timings=timing)
                cv2.resizeWindow(window, *fit_preview_size(output, (1280, 816)))
                cv2.imshow(window, output)
                key = cv2.waitKeyEx(30)
                if key in (27, ord("q"), ord("Q")) or not window_is_open(window):
                    break
                if key in (ord("b"), ord("B")):
                    show_binary = not show_binary
                if key in (ord("d"), ord("D")):
                    debug = not debug
                if key in (ord("s"), ord("S")):
                    save_snapshot(frame)
                if key in (ord("n"), ord("N"), ord("p"), ord("P")):
                    if media.move(1 if key in (ord("n"), ord("N")) else -1):
                        frame = None
                if key in (ord("m"), ord("M"), ord("r"), ord("R")):
                    if key in (ord("m"), ord("M")):
                        mirror = not mirror
                    media.open_file()
                    frame = None
        finally:
            cv2.destroyAllWindows()
