"""Start the T1-T5 pipeline and load the shared resources once."""
from pathlib import Path
from time import perf_counter

import cv2
from .T1 import TESTS_CAMERA, fit_preview, motion_quality, preprocess, save_snapshot
from .T2 import detect_grid
from .T3 import DEFAULT_TEMPLATES, load_templates, load_words, run_t3, format_word_results
from .T4 import T4VideoSource, run_t4
from .T5 import DEBUG, MIRROR, LiveOcclusion, T5Renderer, fit_preview_size, window_is_open


# Original single-image T1-T3 pipeline from enhance_T3_and_build_B1.ipynb.
def process_pipeline(frame, previous_motion_gray=None, *,
                     t3_resources=None):

    pipeline_start = perf_counter()

    # ==========================================
    # T1 — Preprocessing
    # ==========================================

    t1_start = perf_counter()

    small = fit_preview(frame, 1280, 1280)

    motion_gray, motion, sharpness, motion_blur = motion_quality(
        small, previous_motion_gray
    )

    gray, normalized, binary = preprocess(
        small, motion_blur
    )

    t1_ms = (perf_counter() - t1_start) * 1000

    # ==========================================
    # T2 — Grid Detection
    # ==========================================

    t2_start = perf_counter()

    grid = detect_grid(frame, small, binary)

    t2_ms = (perf_counter() - t2_start) * 1000

    # ==========================================
    # T3 — Letter Recognition and Word Search
    # ==========================================

    recognition = None
    t3_ms = 0.0

    if grid is not None and t3_resources is not None:

        t3_start = perf_counter()

        recognition = run_t3(
            warped_image=grid["dst"],
            grid_data=grid,
            words=t3_resources["words"],
            templates=t3_resources["templates"],
            template_holes=t3_resources["template_holes"],
            input_mode="bgr"
        )

        t3_ms = (perf_counter() - t3_start) * 1000

    total_ms = (perf_counter() - pipeline_start) * 1000

    return {
        "t1": {
            "image": frame,
            "small": small,
            "gray": gray,
            "normalized": normalized,
            "binary": binary,
            "motion_gray": motion_gray,
            "motion": motion,
            "sharpness": sharpness,
            "motion_blur": motion_blur
        },

        "t2": grid,

        "t3": recognition,

        "timings_ms": {
            "T1": t1_ms,
            "T2": t2_ms,
            "T3": t3_ms,
            "Total": total_ms
        }
    }


def run(source=TESTS_CAMERA, *, words_path="words.txt", mirror=MIRROR, debug=DEBUG):
    """Use one T1 input, one set of T3 resources and one AR window."""
    if hasattr(cv2, "currentUIFramework") and not cv2.currentUIFramework():
        raise RuntimeError("The live window needs desktop opencv-python, not a headless build.")

    templates, template_holes = load_templates(
        Path(__file__).resolve().parent.parent / DEFAULT_TEMPLATES
    )
    t3_resources = {
        "templates": templates,
        "template_holes": template_holes,
        "words": load_words(words_path)
    }

    with T4VideoSource(source) as video:
        media = video._source
        if not media.is_image:
            # T4 owns the live frame loop and calls T1, T2, T3 and the T5 renderer.
            occ = LiveOcclusion()
            view = T5Renderer(mask_fn=occ)
            return run_t4(video, t3_resources=t3_resources, view=view,
                          mirror=mirror, debug=debug)

        # A still image has no temporal voting or tracking.
        window = "AR Word Search"
        view = T5Renderer()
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
                              f'T3 {timings["T3"]:.1f} ms')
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
